
import arviz as az
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bspline_model import MedianHdiSample


def _progression_range(stats):
    low = min(s.hdi_lower for s in stats)
    high = max(s.hdi_upper for s in stats)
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
    if not np.isclose(first.median, 0):
        lines.append(f'Last / first: {last.median / first.median:.2f}')
    return '<br>'.join(lines)


def session_progression_chart(report):
    sessions = sorted(report.sessions, key=lambda s: s.session_id)
    n = len(sessions)
    if not n:
        raise ValueError('Select at least one session')
    dates = [s.session_id for s in sessions]
    first, last, recovery = [], [], []
    for session in sessions:
        peaks = [stat for phase, stat in session.get_acceleration_peaks() if phase.intensity == 'high']
        first.append(peaks[0])
        last.append(peaks[-1])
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
                if np.isfinite(y[start]) and np.isfinite(y[end]):
                    arrows[name].append({'x': x[end], 'y': y[end], 'ax': x[start], 'ay': y[start], 'text': '',
                                             'xref': 'x'+suffix, 'yref': 'y'+suffix, 'axref': 'x'+suffix, 'ayref': 'y'+suffix,
                                             'arrowhead': 2, 'arrowsize': 1.2, 'arrowwidth': 1.4, 'arrowcolor': '#64748b',
                                             'opacity': .65, 'standoff': 9, 'startstandoff': 8, 'showarrow': True})

    punches = [p.name for p in report.selected_phases if p.intensity == 'high']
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
    uncertainty = [{'label': label, 'method': 'restyle', 'args': [{'error_x.visible': show, 'error_y.visible': show}]}
                   for label, show in [('Medians', False), ('89% HDI', True)]]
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
                                                        (1, 'right', uncertainty, 'buttons')]])
    return fig


def recovery_history_chart(report, *, normalized=False):
    samples = report.recovery_samples()
    dates = sorted(samples.session_id.unique())
    palettes = {'onset': ['#7763ab'], 'high': ['#992d13', '#d85423', '#ec8821', '#b76a05'],
                'low': ['#153e77', '#2169af', '#1596ba', '#087e81'], 'cooldown': ['#232933']}
    fig = make_subplots(specs=[[{'secondary_y': not normalized}]])
    skipped = []
    for intensity, colors in palettes.items():
        phases = samples[samples.intensity == intensity].groupby('interval', sort=False)
        for i, (phase, frame) in enumerate(phases):
            groups = frame.groupby('session_id').value
            means = groups.mean().reindex(dates)
            bounds = groups.quantile([.055, .945]).unstack().reindex(dates)
            recovery = intensity == 'cooldown'
            units = 'BPM' if recovery else 'BPM/s'
            label = 'HRR60' if recovery else f'{phase} · {intensity}'
            hover = '%{y:.3f} ' + units
            values = means
            if normalized:
                first = means.first_valid_index()
                if first is None or np.isclose(means[first], 0):
                    skipped.append(phase)
                    continue
                baseline = means[first]
                values = (means - baseline) * 100 / abs(baseline)
                bounds = (bounds - baseline) * 100 / abs(baseline)
                hover = ('%{y:+.1f}% · %{customdata:.3f} ' + units +
                         f'<br>Baseline {first}: {baseline:.3f} {units}')
            elif recovery:
                label += ' · right axis'
            color = colors[i % len(colors)]
            fig.add_trace(go.Scatter(
                x=dates, y=values, customdata=means, name=label, mode='lines+markers',
                line={'color': color, 'width': 2, 'dash': 'dash' if recovery else 'solid'},
                marker={'size': 8 if recovery else 6, 'symbol': 'diamond' if recovery else 'circle'},
                error_y={'type': 'data', 'symmetric': False, 'visible': False, 'thickness': 1, 'width': 2,
                             'array': bounds[.945] - values, 'arrayminus': values - bounds[.055]},
                hovertemplate=f'<b>{label}</b>  {hover}<extra></extra>',
            ), secondary_y=recovery and not normalized)

    title = 'Change from first available session' if normalized else 'Heart rate response and recovery'
    subtitle = 'Signed change divided by the absolute baseline mean' if normalized else 'Phase peaks on the left · HRR60 on the right'
    if skipped:
        subtitle += ' · Undefined baseline: ' + ', '.join(skipped)
    fig.update_layout(
        template='plotly_white', height=510, hovermode='x unified',
        title=f'{title}<br><sup>{subtitle}</sup>', margin={'t': 115, 'b': 95},
        legend={'orientation': 'h', 'y': -.19, 'x': .5, 'xanchor': 'center'},
        updatemenus=[{'type': 'buttons', 'direction': 'right', 'x': 1, 'xanchor': 'right', 'y': 1.02,
                          'yanchor': 'bottom', 'buttons': [{'label': label, 'method': 'restyle', 'args': [{'error_y.visible': visible}]}
                                                     for label, visible in [('Means', False), ('89% intervals', True)]]}],
    )
    fig.update_xaxes(type='date', hoverformat='%Y-%m-%d %H:%M', showgrid=False)
    fig.update_yaxes(title_text='Change from baseline' if normalized else 'Peak HR change (BPM/s)',
                     ticksuffix='%' if normalized else '', zeroline=True, zerolinecolor='#788697',
                     zerolinewidth=1.5, rangemode='tozero', secondary_y=False)
    if not normalized:
        fig.update_yaxes(title_text='HRR60 (BPM)', showgrid=False, zeroline=False, secondary_y=True)
    return fig


def create_date_selector_dashboard(analytics_list):
    """
    analytics_list: A list of TreadmillAnalytic objects, one per date.
    """
    if not analytics_list:
        raise ValueError('Select at least one session')
    template = 'plotly_white'
    config = analytics_list[0].config
    if any(s.config != config for s in analytics_list):
        raise ValueError('Select one workout schedule for the dashboard')
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,  vertical_spacing=0.1, x_title="Time (Seconds)")

    # Store how many traces we add per date (e.g., Raw + fit + fit band + knots + accel + accel band = 6)
    traces_per_date = 6
    menu_buttons = []

    for i, analytic in enumerate(analytics_list):
        # 1. Extract Data
        time = analytic.time
        hr = analytic.hr
        assert time.shape[0] == hr.shape[0]
        hr_stats = MedianHdiSample(np.median(analytic.post_mu, axis=0), az.hdi(analytic.trace, var_names="mu", hdi_prob=0.89).mu.values)
        # hr_stats = MedianHdiSample.from_samples(analytic.post_mu, analytic.post_mu.shape[0])
        mu_hdi = hr_stats.hdi
        acc_stats = MedianHdiSample(np.median(analytic.post_accel, axis=0), az.hdi(analytic.trace, var_names="accel", hdi_prob=0.89).accel.values)
        # acc_stats = MedianHdiSample.from_samples(analytic.post_accel, analytic.post_accel.shape[0])
        acc_hdi = acc_stats.hdi
        knots = analytic.model.knots.flatten()

        # 2. Add Traces (Set visible=True only for the first date)
        is_visible = (i == 0)

        # Trace A: Raw Data
        fig.add_trace(go.Scatter(
            x=time, y=hr, mode='markers',
            name=f'Raw {analytic.session_id}',
            marker={'color': 'gray', 'opacity': 0.2},
            visible=is_visible
        ), row=1, col=1)

        # Trace B: Smoothed Bayesian Fit
        fig.add_trace(go.Scatter(
            x=time, y=hr_stats.median, mode='lines',
            name=f'Fit {analytic.session_id}',
            line={'color': 'rgba(43, 137, 180, 1)', 'width': 1},
            visible=is_visible
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=np.concatenate([time, time[::-1]]),
            y=np.concatenate([mu_hdi[:, 1], mu_hdi[::-1, 0]]),
            fill='toself', fillcolor='rgba(43, 137, 180, 0.35)',
            line={'color': 'rgba(255,255,255,0)'},
            name="HR 89% HDI", visible=is_visible, hoverinfo="skip"
        ), row=1, col=1)

        # Trace C: Rug for knots
        fig.add_trace(go.Scatter(
            x=knots, y=[hr_stats.median.max() - 5] * len(knots),
            mode='markers', name="Knots", showlegend=bool(knots.size), hoverinfo='skip',
            marker={
                'symbol': 'line-ns-open', # This creates the 'rug' tick shape
                'size': 16,               # Height of the rug tick
                'line': {'width': 2, 'color': "black"}
            },
            visible=is_visible
        ), row=1, col=1)

        # lower subplot: acceleration
        fig.add_trace(go.Scatter(
            x=np.concatenate([time, time[::-1]]),
            y=np.concatenate([acc_hdi[:, 1], acc_hdi[::-1, 0]]),
            fill='toself', fillcolor='rgba(43, 137, 180, 0.35)',
            line={'color': 'rgba(255,255,255,0)'},
            name="Accel 89% HDI", visible=is_visible, hoverinfo="skip"
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=time, y=acc_stats.median, mode='lines',
            name=f'Accel {analytic.session_id}',
            line={'color': 'rgba(43, 137, 180, 1)', 'width': 2},
            visible=is_visible
        ), row=2, col=1)


        # 3. Create visibility mask for this specific date
        # If we have 4 dates, mask looks like: [False, False, True, True, False, False, False, False]
        visibility_mask = [False] * (len(analytics_list) * traces_per_date)
        visibility_mask[i * traces_per_date : (i + 1) * traces_per_date] = [True] * traces_per_date

        # 4. Create the button for this date
        menu_buttons.append({
            'label': str(analytic.session_id),
            'method': "update",
            'args': [{"visible": visibility_mask}, {"title": f"Session Analysis: {analytic.session_id}"}]
        })

    # 5. Add the Menu to the Layout
    fig.update_layout(
        updatemenus=[{
            'active': 0,'buttons': menu_buttons,
            'x': 1.0, 'y': 1.15, 'xanchor': "right", 'yanchor': "top",
            'bgcolor': "rgba(255, 255, 255, 0.8)", # Slight transparency
            'bordercolor': "gray", 'borderwidth': 1
        }],
        # Title adjustment to ensure it doesn't clash
        title={
            'text': f"Session Analysis: {analytics_list[0].session_id}",
            'x': 0.05,          # Keep the title on the far left
            'xanchor': "left"
        },
        height=650, template=template, margin={'t': 120},
        legend={'orientation': 'h', 'y': -.16},
        hovermode="x unified"
    )
    # Label the Top Subplot (Row 1)
    fig.update_yaxes(title_text="Heart Rate (BPM)", row=1, col=1)

    # Label the Bottom Subplot (Row 2)
    fig.update_yaxes(title_text="Acceleration (BPM/s)", row=2, col=1)

    # Optional: Set fixed ranges if you want to keep the scale consistent
    # while switching between sessions in the dropdown
    # fig.update_yaxes(range=[60, 200], row=1, col=1) # Standard HR range
    # fig.update_yaxes(range=[-1, 3], row=2, col=1)   # Standard Accel range

    selected = analytics_list[0].selected_phases
    for phase, (start, end) in config.iter_phases():
        if phase not in selected:
            fig.add_vrect(x0=start, x1=end, fillcolor='#64748b', opacity=.16, line_width=0, layer='below')
        elif phase.intensity != 'low':
            color = '#e08b32' if phase.intensity == 'high' else '#299c85'
            fig.add_vrect(x0=start, x1=end, fillcolor=color, opacity=.10, line_width=0, layer='below')
        label = f'{phase.name} · onset' if phase == config.phases[0] else phase.name
        fig.add_annotation(x=(start + end) / 2, y=1, xref='x', yref='paper', text=label,
                           showarrow=False, yanchor='bottom', font={'color': '#485565'})
    fig.add_hline(y=0, row=2, col=1, line_width=1, line_dash='dot', line_color='#64748b')
    fig.update_xaxes(tickvals=[start for _, (start, _) in config.iter_phases()] + [config.total_duration])
    return fig
