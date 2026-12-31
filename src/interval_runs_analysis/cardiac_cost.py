import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .bspline_model import MedianHdi

COLORS = {'low': ['#153e77', '#2169af', '#1596ba', '#087e81'],
          'high': ['#992d13', '#d85423', '#ec8821', '#b76a05'], 'cooldown': ['#232933']}


class CardiacCostCharts:
    def __init__(self, report):
        self.phases = report.selected_phases
        self.dates = sorted(s.session_id for s in report.sessions)
        if not self.dates:
            raise ValueError('Select at least one session')
        costs = pd.concat([s.get_cardiac_costs() for s in report.sessions])
        self.draws = {(date, phase): frame.cc.to_numpy() for (date, phase), frame in
                      costs.groupby(['session_id', 'interval'], sort=False)}
        self.stats = {p.name: self._series(p.name) for p in self.phases}

    def _series(self, phase, reference=None):
        rows = []
        for date in self.dates:
            values = self.draws.get((date, phase))
            if reference is not None:
                base = self.draws.get((date, reference))
                values = values - base if values is not None and base is not None else None
            if values is None:
                rows.append((np.nan,) * 3)
            else:
                stat = MedianHdi.from_samples(values)
                rows.append((stat.median, stat.hdi_lower, stat.hdi_upper))
        return np.asarray(rows)

    def history(self):
        return self._lines(differences=False)

    def differences(self):
        return self._lines(differences=True)

    def _lines(self, differences):
        groups = [group for group in COLORS if any(p.intensity == group for p in self.phases)
                  and not (differences and group == 'cooldown')]
        if differences and sum(p.intensity == 'high' for p in self.phases) < 2:
            raise ValueError('Cost differences require at least two selected repetitions')
        fig = make_subplots(rows=len(groups), cols=1, shared_xaxes=True, vertical_spacing=.065)
        modes = ['Total beats', 'Average BPM'] if not differences else ['Difference (beats)']
        series = {mode: [] for mode in modes}
        for row, intensity in enumerate(groups, 1):
            phases = [p for p in self.phases if p.intensity == intensity]
            for i, phase in enumerate(phases):
                if differences and i == 0:
                    continue
                refs = [None] if not differences else [phases[0]]
                if differences and i > 1:
                    refs.append(phases[i-1])
                for ref in refs:
                    name = phase.name if ref is None else f'{phase.name} − {ref.name}'
                    previous = ref is not None and ref != phases[0]
                    if ref is not None:
                        series[modes[0]].append(self._series(phase.name, ref.name))
                    else:
                        series[modes[0]].append(self.stats[name])
                        series[modes[1]].append(self.stats[name] * (60 / phase.duration_sec))
                    fig.add_trace(go.Scatter(
                        x=self.dates, name=name, mode='lines+markers', connectgaps=False,
                        visible='legendonly' if previous else True,
                        line={'color': COLORS[intensity][i % len(COLORS[intensity])],
                                  'dash': 'dot' if previous else 'solid'},
                        marker={'size': 7, 'symbol': 'diamond' if previous else 'circle'},
                        error_y={'type': 'data', 'symmetric': False, 'visible': False, 'thickness': 1.5, 'width': 5},
                        hovertemplate=f'{name}: %{{y:.1f}} · 89% HDI [%{{customdata[0]:.1f}}, %{{customdata[1]:.1f}}]<extra></extra>'
                    ), row=row, col=1)
            fig.update_yaxes(row=row, col=1, zeroline=differences, zerolinecolor='#788697',
                             rangemode='tozero' if differences else 'normal')

        buttons = []
        for mode, arrays in series.items():
            unit = 'BPM' if mode == 'Average BPM' else 'beats'
            axes = {f'yaxis{row if row > 1 else ""}.title.text': f'{group.title()} ({unit})'
                    for row, group in enumerate(groups, 1)}
            data = {'y': [a[:, 0].tolist() for a in arrays], 'customdata': [a[:, 1:].tolist() for a in arrays],
                    'error_y.array': [(a[:, 2] - a[:, 0]).tolist() for a in arrays],
                    'error_y.arrayminus': [(a[:, 0] - a[:, 1]).tolist() for a in arrays]}
            if mode == modes[0]:
                for i, trace in enumerate(fig.data):
                    for key, values in data.items():
                        trace[key] = values[i]
                for row, title in enumerate(axes.values(), 1):
                    fig.update_yaxes(title_text=title, row=row, col=1)
            buttons.append({'label': mode, 'method': 'update', 'args': [data, axes]})

        spacing = [{'label': label, 'method': 'relayout', 'args': [{
            f'xaxis{len(groups) if len(groups) > 1 else ""}.type': kind}]}
            for label, kind in [('Equal spacing', 'category'), ('Calendar', 'date')]]
        intervals = [{'label': label, 'method': 'restyle', 'args': [{'error_y.visible': show, 'marker.size': size}]}
                     for label, show, size in [('Medians', False, 7), ('89% HDI', True, 3)]]  # larger markers hide the bars
        menus = [{'x': .5, 'xanchor': 'center', 'buttons': spacing},
                 {'x': 1, 'xanchor': 'right', 'buttons': intervals, 'type': 'buttons', 'direction': 'right'}]
        if not differences:
            menus.append({'x': 0, 'xanchor': 'left', 'buttons': buttons})
        title = 'Additional beats within each workout' if differences else 'Cardiac cost by phase'
        note = ('Relative to the first selected repetition · select dotted lines for consecutive differences'
                if differences else 'Posterior medians · gaps indicate unavailable phases')
        fig.update_layout(template='plotly_white', title={'text': f'{title}<br><sup>{note}</sup>', 'y': .98},
                          height=200*len(groups)+190, margin={'t': 140, 'b': 110}, hovermode='x unified',
                          hoversubplots='axis', legend={'orientation': 'h', 'y': -.20, 'x': .5, 'xanchor': 'center'},
                          updatemenus=[dict(menu, y=1.04, yanchor='bottom') for menu in menus])
        fig.update_xaxes(type='category', tickangle=-30, showgrid=False)
        for trace in fig.data:
            trace.xaxis = f'x{len(groups)}'
        return fig

    def heatmap(self):
        names = [p.name for p in self.phases]
        duration = np.array([p.duration_sec for p in self.phases])
        stats = np.stack([self.stats[name] for name in names], axis=1)
        beats = pd.DataFrame(stats[:, :, 0], columns=names)
        median = beats.median()
        baseline = beats.bfill().iloc[0]
        bpm = beats * 60 / duration
        relative = (beats / median - 1) * 100
        change = (beats / baseline - 1) * 100
        hover = []
        for i, date in enumerate(self.dates):
            row = []
            for j, name in enumerate(names):
                value, low, high = stats[i, j]
                row.append(f'<b>{date} · {name}</b> · {duration[j]} s<br>{value:.1f} beats · {bpm.iloc[i,j]:.1f} BPM'
                           f'<br>89% HDI: [{low:.1f}, {high:.1f}] beats<br>Phase median: {median[name]:.1f} beats'
                           f'<br>vs. median: {relative.iloc[i,j]:+.1f}%<br>vs. first available: {change.iloc[i,j]:+.1f}%')
            hover.append(row)
        fig = go.Figure()
        buttons = []
        modes = [('Phase median', relative, 'Δ median (%)'), ('Average BPM', bpm, 'BPM'),
                 ('First available', change, 'Δ first (%)')]
        for i, (label, values, unit) in enumerate(modes):
            limit = max(1., np.nanmax(np.abs(values.to_numpy())))
            scale = ({'colorscale': ['#f4f8fd', '#65aacd']} if values is bpm else
                     {'colorscale': ['#5da7d3', '#f8fafc', '#ef9954'], 'zmin': -limit, 'zmax': limit})
            fig.add_trace(go.Heatmap(x=names, y=self.dates, z=values.to_numpy(), text=beats.round(1).astype(object).fillna('').to_numpy(),
                                     texttemplate='%{text}', textfont={'color': '#132c41'}, visible=i == 0,
                                     customdata=hover, hovertemplate='%{customdata}<extra></extra>', hoverongaps=False,
                                     xgap=2, ygap=2, colorbar={'title': unit, 'thickness': 14}, **scale))
            buttons.append({'label': label, 'method': 'restyle', 'args': [{'visible': [j == i for j in range(len(modes))]}]})
        fig.update_layout(template='plotly_white', height=max(390, 34*len(self.dates)+180), margin={'t': 145},
                          title={'text': 'Cardiac cost by workout phase<br><sup>Numbers are median beats · color compares each phase · blank = unavailable</sup>', 'y': .98},
                          updatemenus=[{'type': 'buttons', 'direction': 'right', 'x': 0, 'xanchor': 'left', 'y': 1,
                                            'pad': {'b': 30}, 'yanchor': 'bottom', 'buttons': buttons}])
        fig.update_yaxes(type='category', autorange='reversed', showgrid=False)
        fig.update_xaxes(type='category', side='top', showgrid=False)
        return fig
