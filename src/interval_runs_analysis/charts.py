"""Interactive charts of the sessions in a TreadmillReport. Every method returns a Plotly figure."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .bspline_model import MedianHdi
from .sessions import MAX_JUMP_BPM

PHASE_COLORS = {'low': ['#153e77', '#2169af', '#1596ba', '#087e81'],
                'high': ['#992d13', '#d85423', '#ec8821', '#b76a05'], 'cooldown': ['#232933'], 'onset': ['#7763ab']}


def _phase_color(intensity, i):
    colors = PHASE_COLORS[intensity]
    return colors[i % len(colors)]


def _mark_phases(fig, workout, phases):
    """Shade the sprints and cooldown, and in gray whatever is not in phases."""
    for phase, (start, end) in workout.iter_phases():
        if phase not in phases:
            fig.add_vrect(x0=start, x1=end, fillcolor='#64748b', opacity=.16, line_width=0, layer='below')
        elif phase.intensity != 'low':
            color = '#e08b32' if phase.intensity == 'high' else '#299c85'
            fig.add_vrect(x0=start, x1=end, fillcolor=color, opacity=.10, line_width=0, layer='below')
        label = f'{phase.name} · onset' if phase == workout.phases[0] else phase.name
        fig.add_annotation(x=(start + end) / 2, y=1, xref='x', yref='paper', text=label,
                           showarrow=False, yanchor='bottom', font={'color': '#485565'})
    fig.update_xaxes(tickvals=[start for _, (start, _) in workout.iter_phases()] + [workout.total_duration])


def recording_chart(seconds, hr, workout, recording_offset_sec, bad_phases):
    """Readings of a recording that is not fitted yet, against the phases of a workout that may not match it."""
    time = seconds + recording_offset_sec
    jumps = np.flatnonzero(np.abs(np.diff(hr)) > MAX_JUMP_BPM) + 1
    fig = go.Figure([
        go.Scatter(x=time, y=hr, mode='lines+markers', name='Heart rate',
                   line={'color': 'rgba(43, 137, 180, 1)', 'width': 1}, marker={'size': 3}),
        go.Scatter(x=time[jumps], y=hr[jumps], mode='markers', name=f'Jump over {MAX_JUMP_BPM} BPM',
                   marker={'color': '#992d13', 'size': 11, 'symbol': 'x'})])
    _mark_phases(fig, workout, [phase for phase in workout.phases if phase.name not in bad_phases])
    fig.update_layout(height=480, template='plotly_white', hovermode='x unified', showlegend=True,
                      legend={'orientation': 'h', 'y': -.2}, xaxis_title='Workout time (seconds)',
                      yaxis_title='Heart rate (BPM)')
    return fig


def _sorted_sessions(report):
    if not report.sessions:
        raise ValueError('Select at least one session')
    return sorted(report.sessions, key=lambda s: s.session_id)


def _interval_buttons(sizes=None, axes='y'):
    """Buttons that show and hide the error bars. Markers of the given sizes shrink so that they don't hide short bars."""
    buttons = []
    for label, show in [('Medians', False), ('89% HDI', True)]:
        changes = {f'error_{axis}.visible': show for axis in axes}
        if sizes is not None:
            changes['marker.size'] = 3 if show else sizes
        buttons.append({'label': label, 'method': 'restyle', 'args': [changes]})
    return buttons


def _progression_range(stats):
    low = np.nanmin([s.hdi_lower for s in stats])
    high = np.nanmax([s.hdi_upper for s in stats])
    pad = max((high - low) * .15, .01)
    return [low - pad, high + pad]


def _progression_errors(stats):
    return {'type': 'data', 'symmetric': False, 'visible': False, 'color': 'rgba(50,70,90,.5)',
                'width': 2, 'thickness': 1, 'array': [s.hdi_upper - s.median for s in stats],
                'arrayminus': [s.median - s.hdi_lower for s in stats]}


def _progression_hover(index, count, date, first, last, recovery):
    lines = [f'<b>{date}</b> · {index + 1} of {count}', 'Median [89% HDI]']
    for name, stat, unit in [('First', first, 'BPM/s'), ('Last', last, 'BPM/s'), ('HRR60', recovery, 'BPM')]:
        if not np.isfinite(stat.median):
            lines.append(f'{name}: unavailable')
            continue
        fmt = '.1f' if name == 'HRR60' else '.3f'
        lines.append(f'{name}: {stat.median:{fmt}} [{stat.hdi_lower:{fmt}}, {stat.hdi_upper:{fmt}}] {unit}')
    if np.isfinite([first.median, last.median]).all() and not np.isclose(first.median, 0):
        lines.append(f'Last / first: {last.median / first.median:.2f}')
    return '<br>'.join(lines)


class SessionCharts:
    """The readings and fitted curves that every other chart is calculated from."""

    def __init__(self, report):
        if not report.sessions:
            raise ValueError('Select at least one session')
        self.sessions = report.sessions
        self.workout = report.workout
        self.phases = report.selected_phases

    def curves(self):
        """Heart rate and acceleration of one session at a time, chosen from a menu."""
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, x_title="Time (Seconds)")
        for i, session in enumerate(self.sessions):
            self._add_session(fig, session, visible=i == 0)

        fig.update_layout(
            updatemenus=[{
                'active': 0, 'buttons': self._session_buttons(traces_per_session=len(fig.data) // len(self.sessions)),
                'x': 1.0, 'y': 1.15, 'xanchor': "right", 'yanchor': "top",
                'bgcolor': "rgba(255, 255, 255, 0.8)",  # Slight transparency
                'bordercolor': "gray", 'borderwidth': 1
            }],
            # Title adjustment to ensure it doesn't clash
            title={
                'text': f"Session Analysis: {self.sessions[0].session_id}",
                'x': 0.05,          # Keep the title on the far left
                'xanchor': "left"
            },
            height=650, template='plotly_white', margin={'t': 120},
            legend={'orientation': 'h', 'y': -.16},
            hovermode="x unified"
        )
        fig.update_yaxes(title_text="Heart Rate (BPM)", row=1, col=1)
        fig.update_yaxes(title_text="Acceleration (BPM/s)", row=2, col=1)

        # Optional: Set fixed ranges if you want to keep the scale consistent
        # while switching between sessions in the dropdown
        # fig.update_yaxes(range=[60, 200], row=1, col=1) # Standard HR range
        # fig.update_yaxes(range=[-1, 3], row=2, col=1)   # Standard Accel range

        _mark_phases(fig, self.workout, self.phases)
        fig.add_hline(y=0, row=2, col=1, line_width=1, line_dash='dot', line_color='#64748b')
        return fig

    def _add_session(self, fig, session, visible):
        time, hr = session.time, session.model.hr
        assert time.shape[0] == hr.shape[0]
        hr_stats = MedianHdi.from_samples(session.post_mu)
        acc_stats = MedianHdi.from_samples(session.post_accel)
        knots = session.knots.flatten()

        def band(stats, name):
            return go.Scatter(
                x=np.concatenate([time, time[::-1]]),
                y=np.concatenate([stats.hdi_upper, stats.hdi_lower[::-1]]),
                fill='toself', fillcolor='rgba(43, 137, 180, 0.35)',
                line={'color': 'rgba(255,255,255,0)'},
                name=name, visible=visible, hoverinfo="skip")

        def curve(stats, name, width):
            return go.Scatter(x=time, y=stats.median, mode='lines', name=f'{name} {session.session_id}',
                              line={'color': 'rgba(43, 137, 180, 1)', 'width': width}, visible=visible)

        readings = go.Scatter(x=time, y=hr, mode='markers', name=f'Raw {session.session_id}',
                              marker={'color': 'gray', 'opacity': 0.2}, visible=visible)
        rug = go.Scatter(
            x=knots, y=[hr_stats.median.max() - 5] * len(knots),
            mode='markers', name="Knots", hoverinfo='skip',
            marker={
                'symbol': 'line-ns-open',  # This creates the 'rug' tick shape
                'size': 16,                # Height of the rug tick
                'line': {'width': 2, 'color': "black"}
            },
            visible=visible)
        for trace in (readings, curve(hr_stats, 'Fit', 1), band(hr_stats, 'HR 89% HDI'), rug):
            fig.add_trace(trace, row=1, col=1)
        for trace in (band(acc_stats, 'Accel 89% HDI'), curve(acc_stats, 'Accel', 2)):
            fig.add_trace(trace, row=2, col=1)

    def _session_buttons(self, traces_per_session):
        return [{'label': str(session.session_id), 'method': 'update',
                 'args': [{'visible': [shown is session for shown in self.sessions for _ in range(traces_per_session)]},
                          {'title': f'Session Analysis: {session.session_id}'}]}
                for session in self.sessions]


class ResponseCharts:
    """How fast heart rate rises in each sprint and falls afterwards."""

    def __init__(self, report):
        self.sessions = _sorted_sessions(report)
        self.phases = report.selected_phases
        samples = report.recovery_samples()
        dates = sorted(samples.session_id.unique())
        self.stats = {}  # by intensity and phase, with one row per date
        for (intensity, phase), frame in samples.groupby(['intensity', 'interval'], sort=False):
            stats = {date: MedianHdi.from_samples(values.to_numpy()) for date, values in frame.groupby('session_id').value}
            rows = {date: (stat.median, stat.hdi_lower, stat.hdi_upper) for date, stat in stats.items()}
            self.stats.setdefault(intensity, {})[phase] = pd.DataFrame.from_dict(
                rows, orient='index', columns=['median', 'lower', 'upper']).reindex(dates)

    def history(self, *, normalized=False):
        """Punches, recoveries and HRR60 over time, or their change from the first session in percent."""
        fig = make_subplots(specs=[[{'secondary_y': not normalized}]])
        skipped = []
        for intensity in ('onset', 'high', 'low', 'cooldown'):
            for i, (phase, stats) in enumerate(self.stats.get(intensity, {}).items()):
                medians, lower, upper = stats['median'], stats['lower'], stats['upper']
                recovery = intensity == 'cooldown'
                units = 'BPM' if recovery else 'BPM/s'
                label = 'HRR60' if recovery else f'{phase} · {intensity}'
                hover = '%{y:.3f} ' + units
                values = medians
                if normalized:
                    first = medians.first_valid_index()
                    if first is None or np.isclose(medians[first], 0):
                        skipped.append(phase)
                        continue
                    baseline = medians[first]
                    values, lower, upper = ((stat - baseline) * 100 / abs(baseline) for stat in (medians, lower, upper))
                    hover = ('%{y:+.1f}% · %{customdata:.3f} ' + units +
                             f'<br>Baseline {first}: {baseline:.3f} {units}')
                elif recovery:
                    label += ' · right axis'
                fig.add_trace(go.Scatter(
                    x=stats.index, y=values, customdata=medians, name=label, mode='lines+markers',
                    line={'color': _phase_color(intensity, i), 'width': 2, 'dash': 'dash' if recovery else 'solid'},
                    marker={'size': 8 if recovery else 6, 'symbol': 'diamond' if recovery else 'circle'},
                    error_y={'type': 'data', 'symmetric': False, 'visible': False, 'thickness': 1.5, 'width': 4,
                                 'array': upper - values, 'arrayminus': values - lower},
                    hovertemplate=f'<b>{label}</b>  {hover}<extra></extra>',
                ), secondary_y=recovery and not normalized)

        title = 'Change from first available session' if normalized else 'Heart rate response and recovery'
        subtitle = 'Signed change divided by the absolute baseline median' if normalized else 'Phase peaks on the left · HRR60 on the right'
        if skipped:
            subtitle += ' · Undefined baseline: ' + ', '.join(skipped)
        fig.update_layout(
            template='plotly_white', height=510, hovermode='x unified',
            title=f'{title}<br><sup>{subtitle}</sup>', margin={'t': 115, 'b': 95},
            legend={'orientation': 'h', 'y': -.19, 'x': .5, 'xanchor': 'center'},
            updatemenus=[{'type': 'buttons', 'direction': 'right', 'x': 1, 'xanchor': 'right', 'y': 1.02,
                              'yanchor': 'bottom', 'buttons': _interval_buttons(sizes=[trace.marker.size for trace in fig.data])}],
        )
        fig.update_xaxes(type='date', hoverformat='%Y-%m-%d %H:%M', showgrid=False)
        fig.update_yaxes(title_text='Change from baseline' if normalized else 'Peak HR change (BPM/s)',
                         ticksuffix='%' if normalized else '', zeroline=True, zerolinecolor='#788697',
                         zerolinewidth=1.5, rangemode='tozero', secondary_y=False)
        if not normalized:
            fig.update_yaxes(title_text='HRR60 (BPM)', showgrid=False, zeroline=False, secondary_y=True)
        return fig

    def progression(self):
        """First punch against HRR60 and against the last punch, with one point per session."""
        n = len(self.sessions)
        dates = [s.session_id for s in self.sessions]
        first, last, recovery = [], [], []
        for session in self.sessions:
            first_punch, last_punch = session.get_first_last_punch()
            first.append(first_punch)
            last.append(last_punch)
            recovery.append(session.get_hrr60()[1])
        hover = [_progression_hover(i, n, date, first[i], last[i], recovery[i]) for i, date in enumerate(dates)]
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=.14,
                            subplot_titles=('Acceleration vs. recovery', 'First vs. last punch'))
        labels = [''] * n
        labels[0], labels[-1] = 'First', 'Latest' if n > 1 else 'Only session'
        symbols = ['circle'] * n
        symbols[0], symbols[-1] = 'circle-open', 'diamond'
        x = [s.median for s in first]
        paths = {'First → latest': [(0, n - 1)] if n > 1 else [], 'All sessions': list(zip(range(n - 1), range(1, n))),
                 'Last 3': [(i - 1, i) for i in range(max(1, n - 2), n)], 'No arrows': []}
        arrows = {key: [] for key in paths}
        for col, stats in enumerate((recovery, last), start=1):
            y = [s.median for s in stats]
            fig.add_trace(go.Scatter(
                x=x, y=y, mode='markers+text', text=labels, textfont={'size': 12, 'color': '#26364a'},
                textposition=['top center'] * (n - 1) + ['bottom center'],
                marker={'color': list(range(n)), 'coloraxis': 'coloraxis', 'symbol': symbols,
                            'size': [14 if label else 10 for label in labels], 'line': {'color': '#24364a', 'width': 1.3}},
                unselected={'marker': {'opacity': .16}, 'textfont': {'color': '#aab3bf'}},
                selected={'marker': {'opacity': 1, 'size': 17}}, customdata=hover,
                hovertemplate='%{customdata}<extra></extra>', error_x=_progression_errors(first),
                error_y=_progression_errors(stats), cliponaxis=False), row=1, col=col)
            suffix = '' if col == 1 else '2'
            for name, pairs in paths.items():
                for start, end in pairs:
                    if np.isfinite([x[start], x[end], y[start], y[end]]).all():
                        arrows[name].append({'x': x[end], 'y': y[end], 'ax': x[start], 'ay': y[start], 'text': '',
                                                 'xref': 'x'+suffix, 'yref': 'y'+suffix, 'axref': 'x'+suffix, 'ayref': 'y'+suffix,
                                                 'arrowhead': 2, 'arrowsize': 1.2, 'arrowwidth': 1.4, 'arrowcolor': '#64748b',
                                                 'opacity': .65, 'standoff': 9, 'startstandoff': 8, 'showarrow': True})

        punches = [p.name for p in self.phases if p.intensity == 'high']
        first_title = f'{punches[0]} · first selected punch (BPM/s)'
        fig.update_xaxes(title_text=first_title, range=_progression_range(first), row=1, col=1)
        fig.update_yaxes(title_text='HRR60 (BPM)', row=1, col=1)
        if not any(np.isfinite(s.median) for s in recovery):
            fig.add_annotation(x=.5, y=.5, xref='x domain', yref='y domain', text='HRR60 unavailable', showarrow=False)
        lo, hi = _progression_range(first + last)
        fig.update_xaxes(title_text=first_title, range=[lo, hi], constrain='domain', row=1, col=2)
        fig.update_yaxes(title_text=f'{punches[-1]} · last punch (BPM/s)', range=[lo, hi], scaleanchor='x2', scaleratio=1,
                         constrain='domain', row=1, col=2)
        for corner, color, label, pos in [(lo, '#148882', 'Last > first', .04), (hi, '#c97925', 'Last < first', .96)]:
            fig.add_shape(type='path', path=f'M {lo},{lo} L {hi},{hi} L {corner},{lo + hi - corner} Z',
                          fillcolor=color, opacity=.06, line_width=0, layer='below', row=1, col=2)
            fig.add_annotation(x=pos, y=1-pos, xref='x2 domain', yref='y2 domain', text=label, showarrow=False,
                               xanchor='left' if corner == lo else 'right', font={'color': color, 'size': 11})
        fig.add_shape(type='line', x0=lo, y0=lo, x1=hi, y1=hi, layer='below', row=1, col=2,
                      line={'color': '#8291a2', 'dash': 'dash', 'width': 1.3})
        fixed = [a.to_plotly_json() for a in fig.layout.annotations]
        selection = [{'label': 'All sessions', 'method': 'restyle', 'args': [{'selectedpoints': None}]}]
        selection.extend({'label': date, 'method': 'restyle', 'args': [{'selectedpoints': [[i], [i]]}]}
                         for i, date in enumerate(dates))
        trajectory = [{'label': name, 'method': 'relayout', 'args': [{'annotations': fixed + items}]}
                      for name, items in arrows.items()]
        ticks = sorted({0, n - 1})
        fig.update_layout(
            template='plotly_white', height=600, showlegend=False, margin={'t': 130, 'b': 110, 'l': 70, 'r': 35},
            title={'text': 'Session progression', 'x': .02, 'y': .98}, hoverlabel={'align': 'left'},
            annotations=fixed + arrows['First → latest'],
            coloraxis={'colorscale': 'Viridis', 'cmin': 0, 'cmax': max(n-1, 1), 'showscale': n > 1,
                           'colorbar': {'orientation': 'h', 'y': -.18, 'yanchor': 'top', 'len': .65, 'thickness': 10,
                                         'tickvals': ticks, 'ticktext': [dates[i] for i in ticks]}},
            updatemenus=[{'x': pos, 'xanchor': anchor, 'y': 1.13, 'yanchor': 'bottom', 'buttons': buttons,
                              'type': kind, 'direction': 'right' if kind == 'buttons' else 'down', 'font': {'size': 12}}
                         for pos, anchor, buttons, kind in [(0, 'left', selection, 'dropdown'),
                                                            (.5, 'center', trajectory, 'dropdown'),
                                                            (1, 'right', _interval_buttons(axes='xy'), 'buttons')]])
        return fig


class CardiacCostCharts:
    """How many heartbeats each phase takes."""

    def __init__(self, report):
        self.phases = report.selected_phases
        sessions = _sorted_sessions(report)
        self.dates = [s.session_id for s in sessions]
        costs = pd.concat([s.get_cardiac_costs() for s in sessions])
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
        groups = [group for group in PHASE_COLORS if any(p.intensity == group for p in self.phases)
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
                        line={'color': _phase_color(intensity, i),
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
        menus = [{'x': .5, 'xanchor': 'center', 'buttons': spacing},
                 {'x': 1, 'xanchor': 'right', 'buttons': _interval_buttons(sizes=7), 'type': 'buttons', 'direction': 'right'}]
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
