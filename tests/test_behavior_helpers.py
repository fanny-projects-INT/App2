import unittest
import pandas as pd
from dashboard.behavior import recent_sessions


class BehaviorHelperTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({'Date':pd.to_datetime(['2026-10-01','2026-10-02','2026-10-02']),
                             'Version':[1,2,10], 'Protocol':[1,2,3]})

    def test_recent_sessions_order_versions_numerically_and_keep_distinct_rows(self):
        sessions=recent_sessions(self.frame())
        self.assertEqual([s['version'] for s in sessions],['10','2','1'])
        self.assertEqual([s['label'] for s in sessions],['Task','Training 2','Training 1'])
        self.assertEqual(len(recent_sessions(pd.concat([self.frame(),self.frame()]))),6)

    def test_global_failure_curve_overlays_sessions_without_mutating_cache(self):
        import plotly.graph_objects as go
        from dashboard.behavior import combined_failure_figure
        sessions=go.Figure(go.Scatter(x=[1,2],y=[.2,.3],name='2026-10-08'))
        sessions.update_xaxes(range=[0,30])
        distribution=go.Figure([
            go.Bar(x=[1,2],y=[.1,.4]),
            go.Scatter(x=[1,2],y=[.15,.35],fill='tozeroy')])
        distribution.update_xaxes(range=[.5,50.5])
        before=(sessions.to_json(),distribution.to_json())
        merged=combined_failure_figure({'kde_failures_by_session':sessions,
                                       'histogram_kde_failures':distribution})
        self.assertEqual(len(merged.data),2)
        self.assertEqual(merged.data[-1].line.color,'#111111')
        self.assertEqual(merged.data[-1].line.dash,'dash')
        self.assertIsNone(merged.data[-1].fill)
        self.assertEqual(list(merged.data[-1].y),[.15,.35])
        self.assertEqual(tuple(merged.layout.xaxis.range),(0,30))
        self.assertEqual((sessions.to_json(),distribution.to_json()),before)
        fallback=combined_failure_figure({'histogram_kde_failures':distribution})
        self.assertEqual(len(fallback.data),1)
        self.assertEqual(tuple(fallback.layout.xaxis.range),(0,30))

