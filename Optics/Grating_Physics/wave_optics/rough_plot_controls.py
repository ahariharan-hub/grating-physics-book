"""Shared display controls for rough-mask realization and average panels."""
import numpy as np
import ipywidgets as widgets


class RoughPlotControls:
    def __init__(self, names):
        style = {'description_width': 'initial'}
        self.scale = widgets.ToggleButtons(options=['Log', 'Linear'], description='Scale')
        self.fx = widgets.Dropdown(description='Vertical cut: f_x', style=style)
        self.fy = widgets.Dropdown(description='Horizontal cut: f_y', style=style)
        self.rows = []
        panels = []
        for name in names:
            auto = widgets.Checkbox(value=True, description='Auto', indent=False, layout=widgets.Layout(width='75px'))
            defaults = (-14,14,-30,30) if 'map' in name.lower() else (-30,30,1e-9,1)
            if 'Running' in name:
                defaults = (1,50,1e-9,1)
            fields = [widgets.FloatText(value=v, description=label, style=style, layout=widgets.Layout(width='155px'))
                      for label,v in zip(('x min','x max','y min','y max'),defaults)]
            self.rows.append((auto,fields,'map' in name.lower()))
            panels.append(widgets.VBox([
                widgets.Label(name),
                widgets.HBox([auto,*fields], layout=widgets.Layout(flex_flow='row wrap'))]))
        self.color_auto = widgets.Checkbox(value=True, description='Auto color range')
        self.color_min = widgets.FloatText(value=-80, description='Color min', style=style)
        self.color_max = widgets.FloatText(value=0, description='Color max', style=style)
        self.apply = widgets.Button(description='Apply limits', icon='check')
        self.error = widgets.HTML()
        limits = widgets.Accordion(children=[widgets.VBox([
            widgets.HTML('Frequencies: cycles/um. Profile y limits: weights in both scales. Color limits: dB in Log, weights in Linear.'),
            *panels, widgets.HBox([self.color_auto,self.color_min,self.color_max],
                                 layout=widgets.Layout(flex_flow='row wrap')),self.apply,self.error])], selected_index=None)
        limits.set_title(0,'Individual axes and color limits')
        self.widget = widgets.VBox([self.scale, widgets.HBox([self.fx,self.fy]),limits])

    def frequencies(self, fx, fy, period):
        for control,frequencies,default in ((self.fx,fx*1000,1000/period),(self.fy,fy*1000,0)):
            target = default if control.value is None else control.value
            control.options = [(f'{f:g}',float(f)) for f in frequencies]
            control.value = float(frequencies[np.argmin(abs(frequencies-target))])

    def settings(self):
        log = self.scale.value == 'Log'
        limits = []
        try:
            for auto,fields,is_map in self.rows:
                values = tuple(f.value for f in fields)
                if not auto.value and (not np.isfinite(values).all() or values[0]>=values[1] or values[2]>=values[3]
                                       or (log and not is_map and values[2]<=0)):
                    raise ValueError('Use finite min < max; logarithmic profile y limits must be positive.')
                limits.append(None if auto.value else values)
            colors = None if self.color_auto.value else (self.color_min.value,self.color_max.value)
            if colors is not None and (not np.isfinite(colors).all() or colors[0]>=colors[1]):
                raise ValueError('Color limits need finite min < max.')
        except ValueError as exc:
            self.error.value = str(exc)
            return None
        self.error.value = ''
        return dict(logarithmic=log,fx_cut=self.fx.value,fy_cut=self.fy.value,limits=limits,color_limits=colors)

    def observe(self, callback):
        for control in (self.scale,self.fx,self.fy):
            control.observe(callback,names='value')
        self.apply.on_click(callback)


def draw_spectral_map(ax, fx, fy, intensity, finite, logarithmic, color_limits):
    colors = 10*np.log10(np.maximum(intensity,1e-300)) if logarithmic else intensity
    lo,hi = color_limits or ((-80,0) if logarithmic else (0,1))
    if finite:
        dx,dy = fx[1]-fx[0],fy[1]-fy[0]
        return ax.imshow(colors,origin='lower',extent=(fx[0]-dx/2,fx[-1]+dx/2,fy[0]-dy/2,fy[-1]+dy/2),
                         interpolation='nearest',aspect='auto',cmap='magma',vmin=lo,vmax=hi)
    xx,yy = np.meshgrid(fx,fy)
    visible = colors>=lo if logarithmic else np.ones(intensity.shape,dtype=bool)
    artist = ax.scatter(xx[visible],yy[visible],c=colors[visible],s=12,cmap='magma',vmin=lo,vmax=hi,edgecolors='none')
    ax.set_facecolor('black')
    ax.set(xlim=(fx[0],fx[-1]),ylim=(fy[0],fy[-1]))
    return artist


def draw_profile(ax, frequency, values, *, finite, logarithmic, color, label, offset=0, groups=2, floor=1e-9):
    if finite:
        ax.plot(frequency,np.maximum(values,floor) if logarithmic else values,color=color,label=label,lw=1.2)
    else:
        step = frequency[1]-frequency[0]
        bottom = floor if logarithmic else 0
        keep = values>bottom
        ax.bar(frequency[keep]+offset*step,values[keep]-bottom,bottom=bottom,width=.8/groups*step,
               color=color,label=label)
    ax.set(yscale='log' if logarithmic else 'linear')
