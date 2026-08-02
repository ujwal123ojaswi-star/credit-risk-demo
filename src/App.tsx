import { useState } from 'react'
import Plot from './Plot'
import data from './data/data.json'

interface ModelMetrics {
  roc_auc: number
  gini: number
  ks: number
  ks_at_population_pct: number
  precision: number
  recall: number
  f1: number
  confusion_matrix: number[][]
}

const meta = data.meta
const metrics = data.metrics as { logistic_regression: ModelMetrics; gradient_boosting: ModelMetrics }
const rocCurve = data.roc_curve
const deciles = data.risk_deciles
const calibration = data.calibration
const lrDrivers = data.lr_drivers
const permDrivers = data.permutation_drivers
const topDecileCapture = data.top_decile_capture
const topTwoDecileCapture = data.top_two_decile_capture

const GOLD = '#C6A15B'
const BRONZE = '#8B7355'
const MUTED = 'rgba(255,255,255,0.35)'
const RED = '#e08585'
const GREEN = '#8fd19e'

const FEATURE_LABELS: Record<string, string> = {
  max_delinquency: 'Worst delinquency severity (6-mo)',
  recent_delinquency: 'Most recent month delinquency',
  months_delinquent: 'Months delinquent (of 6)',
  delinquency_streak: 'Current delinquency streak',
  avg_delinquency: 'Average delinquency status',
  total_pay_amt: 'Total payments made (6-mo)',
  total_bill_amt: 'Total billed amount (6-mo)',
  pay_bill_diff: 'Payments minus bills (6-mo)',
  pay_amt_trend: 'Payment trend (recent vs. 6mo ago)',
  LIMIT_BAL: 'Credit limit',
  AGE: 'Age',
  last_utilization: 'Most recent utilization',
  max_utilization: 'Peak utilization (6-mo)',
  avg_utilization: 'Average utilization',
  utilization_trend: 'Utilization trend',
  avg_pay_to_bill_ratio: 'Avg payment-to-bill ratio',
  min_pay_to_bill_ratio: 'Worst payment-to-bill ratio',
  EDUCATION_CLEAN: 'Education level',
  MARRIAGE_CLEAN: 'Marital status',
  SEX: 'Sex',
}

const LEVEL_LABELS: Record<string, string> = {
  EDUCATION_CLEAN_1: 'Education: graduate school',
  EDUCATION_CLEAN_2: 'Education: university',
  EDUCATION_CLEAN_3: 'Education: high school',
  EDUCATION_CLEAN_4: 'Education: other/unknown',
  MARRIAGE_CLEAN_1: 'Marital status: married',
  MARRIAGE_CLEAN_2: 'Marital status: single',
  MARRIAGE_CLEAN_3: 'Marital status: other',
  SEX_1: 'Sex: male',
  SEX_2: 'Sex: female',
}

function featureLabel(f: string): string {
  const stripped = f.replace(/^(num|cat)__/, '')
  return LEVEL_LABELS[stripped] ?? FEATURE_LABELS[stripped] ?? stripped.replace(/_/g, ' ')
}

const LAYOUT_BASE = {
  paper_bgcolor: '#0A0A0A',
  plot_bgcolor: '#131313',
  font: { color: '#F2EFE9', family: 'Inter, sans-serif' },
  xaxis: { gridcolor: 'rgba(255,255,255,0.08)', zerolinecolor: 'rgba(255,255,255,0.14)' },
  yaxis: { gridcolor: 'rgba(255,255,255,0.08)', zerolinecolor: 'rgba(255,255,255,0.14)' },
  margin: { t: 50, b: 60, l: 70, r: 30 },
}

const fmtPct = (v: number, d = 1) => `${(v * 100).toFixed(d)}%`

function Kpi({ label, value }: { label: string; value: string }) {
  return (
    <div className="border border-border bg-surface p-4 transition-colors hover:border-accent">
      <p className="text-xs uppercase tracking-wider text-text-muted">{label}</p>
      <p className="mt-1 text-2xl font-semibold text-accent">{value}</p>
    </div>
  )
}

function ConfusionTable({ title, m }: { title: string; m: ModelMetrics }) {
  const [[tn, fp], [fn, tp]] = m.confusion_matrix
  const total = tn + fp + fn + tp
  return (
    <div className="border border-border bg-surface p-4">
      <p className="text-xs uppercase tracking-wider text-accent">{title}</p>
      <p className="mt-1 text-[11px] text-text-muted">{total.toLocaleString()} held-out test accounts</p>
      <table className="mt-3 w-full text-center text-sm">
        <thead>
          <tr className="text-text-muted">
            <th className="p-2 font-normal" />
            <th className="p-2 font-normal">Predicted: no default</th>
            <th className="p-2 font-normal">Predicted: default</th>
          </tr>
        </thead>
        <tbody>
          <tr className="border-t border-border">
            <td className="p-2 text-left text-text-muted">Actual: no default</td>
            <td className="p-2 text-text">{tn.toLocaleString()}</td>
            <td className="p-2 text-red-300">{fp.toLocaleString()}</td>
          </tr>
          <tr className="border-t border-border">
            <td className="p-2 text-left text-text-muted">Actual: default</td>
            <td className="p-2 text-red-300">{fn.toLocaleString()}</td>
            <td className="p-2 text-accent">{tp.toLocaleString()}</td>
          </tr>
        </tbody>
      </table>
    </div>
  )
}

function ModelPerformanceTab() {
  const rows: { label: string; lr: number; gbm: number; fmt: (v: number) => string }[] = [
    { label: 'ROC-AUC', lr: metrics.logistic_regression.roc_auc, gbm: metrics.gradient_boosting.roc_auc, fmt: (v) => v.toFixed(3) },
    { label: 'Gini coefficient', lr: metrics.logistic_regression.gini, gbm: metrics.gradient_boosting.gini, fmt: (v) => v.toFixed(3) },
    { label: 'KS statistic', lr: metrics.logistic_regression.ks, gbm: metrics.gradient_boosting.ks, fmt: (v) => v.toFixed(3) },
    { label: 'Precision (default)', lr: metrics.logistic_regression.precision, gbm: metrics.gradient_boosting.precision, fmt: fmtPct },
    { label: 'Recall (default)', lr: metrics.logistic_regression.recall, gbm: metrics.gradient_boosting.recall, fmt: fmtPct },
    { label: 'F1', lr: metrics.logistic_regression.f1, gbm: metrics.gradient_boosting.f1, fmt: (v) => v.toFixed(3) },
  ]
  return (
    <div>
      <p className="mb-4 text-sm text-text-muted">
        Gradient boosting is the champion model on every metric that matters for a credit scorecard: ROC-AUC{' '}
        {metrics.gradient_boosting.roc_auc.toFixed(3)} vs {metrics.logistic_regression.roc_auc.toFixed(3)}, Gini{' '}
        {metrics.gradient_boosting.gini.toFixed(3)} vs {metrics.logistic_regression.gini.toFixed(3)}, and KS{' '}
        {metrics.gradient_boosting.ks.toFixed(3)} vs {metrics.logistic_regression.ks.toFixed(3)}. Both models are
        sample-weighted / class-weighted for the {fmtPct(meta.default_rate_overall, 1)} default rate rather than
        optimizing raw accuracy.
      </p>
      <div className="overflow-x-auto border border-border">
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-border text-text-muted">
              <th className="whitespace-nowrap px-3 py-2 font-normal">Metric</th>
              <th className="whitespace-nowrap px-3 py-2 text-right font-normal">Logistic regression</th>
              <th className="whitespace-nowrap px-3 py-2 text-right font-normal">Gradient boosting</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label} className="border-b border-border/50">
                <td className="whitespace-nowrap px-3 py-2">{r.label}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right">{r.fmt(r.lr)}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right text-accent">{r.fmt(r.gbm)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-6">
        <Plot
          data={[
            {
              x: rocCurve.map((p) => p.fpr),
              y: rocCurve.map((p) => p.tpr),
              type: 'scatter',
              mode: 'lines',
              name: `Gradient boosting (AUC ${metrics.gradient_boosting.roc_auc.toFixed(3)})`,
              line: { color: GOLD, width: 2 },
            },
            {
              x: [0, 1],
              y: [0, 1],
              type: 'scatter',
              mode: 'lines',
              name: 'Random classifier',
              line: { color: MUTED, dash: 'dot' },
            },
          ]}
          layout={{
            ...LAYOUT_BASE,
            title: { text: 'ROC Curve — held-out test set (n=9,000)' },
            xaxis: { ...LAYOUT_BASE.xaxis, title: { text: 'False Positive Rate' } },
            yaxis: { ...LAYOUT_BASE.yaxis, title: { text: 'True Positive Rate' } },
            legend: { orientation: 'h', y: -0.2 },
            height: 400,
          }}
          useResizeHandler
          style={{ width: '100%' }}
          config={{ displayModeBar: false }}
        />
      </div>

      <div className="mt-6 grid gap-6 md:grid-cols-2">
        <ConfusionTable title="Logistic regression — confusion matrix" m={metrics.logistic_regression} />
        <ConfusionTable title="Gradient boosting — confusion matrix" m={metrics.gradient_boosting} />
      </div>
    </div>
  )
}

function RiskSegmentationTab() {
  return (
    <div>
      <p className="mb-4 text-sm text-text-muted">
        Every borrower in the 9,000-account test set is scored by the champion model and bucketed into deciles by
        predicted default probability (decile 1 = riskiest 10%). This is the operational view a retail bank uses to
        prioritize collections, underwriting review, and reserve allocation.
      </p>
      <div className="border border-accent/40 bg-surface p-4 text-sm text-text">
        The riskiest <b className="text-accent">10%</b> of borrowers account for{' '}
        <b className="text-accent">{fmtPct(topDecileCapture, 1)}</b> of all defaults in the test set (default rate{' '}
        {fmtPct(deciles[0].default_rate, 1)} vs. a {fmtPct(meta.default_rate_overall, 1)} portfolio average). The
        riskiest <b className="text-accent">20%</b> account for <b className="text-accent">{fmtPct(topTwoDecileCapture, 1)}</b> of
        all defaults.
      </div>

      <div className="mt-6 grid gap-6 md:grid-cols-2">
        <Plot
          data={[
            {
              x: deciles.map((d) => d.decile),
              y: deciles.map((d) => d.default_rate),
              type: 'bar',
              marker: { color: GOLD },
              name: 'Default rate',
            },
          ]}
          layout={{
            ...LAYOUT_BASE,
            title: { text: 'Default rate by risk decile (1 = riskiest)' },
            xaxis: { ...LAYOUT_BASE.xaxis, title: { text: 'Risk decile' }, dtick: 1 },
            yaxis: { ...LAYOUT_BASE.yaxis, title: { text: 'Actual default rate' }, tickformat: '.0%' },
            shapes: [
              {
                type: 'line',
                x0: 0.5,
                x1: 10.5,
                y0: meta.default_rate_overall,
                y1: meta.default_rate_overall,
                line: { color: BRONZE, dash: 'dash', width: 1.5 },
              },
            ],
            height: 380,
          }}
          useResizeHandler
          style={{ width: '100%' }}
          config={{ displayModeBar: false }}
        />
        <Plot
          data={[
            {
              x: [0, ...deciles.map((d) => d.cum_pct_of_population)],
              y: [0, ...deciles.map((d) => d.cum_pct_of_defaults)],
              type: 'scatter',
              mode: 'lines+markers',
              name: 'Model targeting',
              line: { color: GOLD, width: 2 },
            },
            {
              x: [0, 1],
              y: [0, 1],
              type: 'scatter',
              mode: 'lines',
              name: 'Random targeting',
              line: { color: MUTED, dash: 'dot' },
            },
          ]}
          layout={{
            ...LAYOUT_BASE,
            title: { text: 'Cumulative gains — loss concentration' },
            xaxis: { ...LAYOUT_BASE.xaxis, title: { text: '% of borrowers contacted (riskiest first)' }, tickformat: '.0%' },
            yaxis: { ...LAYOUT_BASE.yaxis, title: { text: '% of all defaults captured' }, tickformat: '.0%' },
            legend: { orientation: 'h', y: -0.25 },
            height: 380,
          }}
          useResizeHandler
          style={{ width: '100%' }}
          config={{ displayModeBar: false }}
        />
      </div>

      <p className="mt-6 mb-2 text-sm font-medium text-text">Full risk-decile table (test set, n=9,000)</p>
      <div className="overflow-x-auto border border-border">
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-border text-text-muted">
              <th className="whitespace-nowrap px-3 py-2 font-normal">Decile</th>
              <th className="whitespace-nowrap px-3 py-2 text-right font-normal">Borrowers</th>
              <th className="whitespace-nowrap px-3 py-2 text-right font-normal">Defaults</th>
              <th className="whitespace-nowrap px-3 py-2 text-right font-normal">Default rate</th>
              <th className="whitespace-nowrap px-3 py-2 text-right font-normal">Avg. predicted prob.</th>
              <th className="whitespace-nowrap px-3 py-2 text-right font-normal">% of all defaults</th>
              <th className="whitespace-nowrap px-3 py-2 text-right font-normal">Cumulative %</th>
            </tr>
          </thead>
          <tbody>
            {deciles.map((d) => (
              <tr key={d.decile} className="border-b border-border/50">
                <td className="whitespace-nowrap px-3 py-2">{d.decile === 1 ? '1 (riskiest)' : d.decile === 10 ? '10 (safest)' : d.decile}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right">{d.n_borrowers.toLocaleString()}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right">{d.n_defaults.toLocaleString()}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right text-accent">{fmtPct(d.default_rate)}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right">{fmtPct(d.avg_predicted_prob)}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right">{fmtPct(d.pct_of_total_defaults)}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right">{fmtPct(d.cum_pct_of_defaults)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function CalibrationTab() {
  const maxVal = Math.max(...calibration.map((c) => Math.max(c.predicted_mean, c.actual_rate))) * 1.1
  return (
    <div>
      <p className="mb-4 text-sm text-text-muted">
        Mean predicted probability vs. actual observed default rate, per risk decile. Rank ordering is sound and
        monotonic in both series, but predicted probabilities run consistently higher than actual outcomes across
        every decile — an expected side effect of sample-weighting the model to correct for the{' '}
        {fmtPct(meta.default_rate_overall, 1)} default rate: reweighting improves separation (Gini/KS) but shifts the
        raw probability scale upward. A production deployment would add a post-hoc recalibration step (Platt scaling
        or isotonic regression) before treating these outputs as literal probabilities rather than a risk ranking.
      </p>
      <Plot
        data={[
          {
            x: calibration.map((c) => c.predicted_mean),
            y: calibration.map((c) => c.actual_rate),
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Model (by decile)',
            line: { color: GOLD, width: 2 },
            text: calibration.map((c) => `Decile ${c.bin}`),
          },
          {
            x: [0, maxVal],
            y: [0, maxVal],
            type: 'scatter',
            mode: 'lines',
            name: 'Perfect calibration',
            line: { color: MUTED, dash: 'dot' },
          },
        ]}
        layout={{
          ...LAYOUT_BASE,
          title: { text: 'Calibration — predicted vs. actual default rate by decile' },
          xaxis: { ...LAYOUT_BASE.xaxis, title: { text: 'Mean predicted probability' }, tickformat: '.0%' },
          yaxis: { ...LAYOUT_BASE.yaxis, title: { text: 'Actual observed default rate' }, tickformat: '.0%' },
          legend: { orientation: 'h', y: -0.2 },
          height: 420,
        }}
        useResizeHandler
        style={{ width: '100%' }}
        config={{ displayModeBar: false }}
      />
    </div>
  )
}

function RiskDriversTab() {
  const perm = [...permDrivers].sort((a, b) => a.importance_mean - b.importance_mean)
  const lr = [...lrDrivers].sort((a, b) => Math.abs(a.coefficient) - Math.abs(b.coefficient))
  return (
    <div>
      <p className="mb-4 text-sm text-text-muted">
        Two independent views of what drives predicted risk: permutation importance (drop in ROC-AUC when a feature
        is shuffled) for the gradient-boosting champion, and standardized coefficients from the logistic regression.
        Both agree that delinquency history dominates.
      </p>
      <Plot
        data={[
          {
            x: perm.map((d) => d.importance_mean),
            y: perm.map((d) => featureLabel(d.feature)),
            type: 'bar',
            orientation: 'h',
            marker: { color: GOLD },
            error_x: { type: 'data', array: perm.map((d) => d.importance_std), color: 'rgba(255,255,255,0.4)' },
          },
        ]}
        layout={{
          ...LAYOUT_BASE,
          title: { text: 'Top risk drivers — permutation importance (gradient boosting)' },
          xaxis: { ...LAYOUT_BASE.xaxis, title: { text: 'Drop in ROC-AUC when shuffled' } },
          yaxis: { ...LAYOUT_BASE.yaxis, type: 'category' },
          margin: { ...LAYOUT_BASE.margin, l: 220 },
          height: 460,
        }}
        useResizeHandler
        style={{ width: '100%' }}
        config={{ displayModeBar: false }}
      />

      <div className="mt-8">
        <Plot
          data={[
            {
              x: lr.map((d) => d.coefficient),
              y: lr.map((d) => featureLabel(d.feature)),
              type: 'bar',
              orientation: 'h',
              marker: { color: lr.map((d) => (d.coefficient >= 0 ? RED : GREEN)) },
            },
          ]}
          layout={{
            ...LAYOUT_BASE,
            title: { text: 'Top factors — logistic regression coefficients (standardized)' },
            xaxis: { ...LAYOUT_BASE.xaxis, title: { text: 'Coefficient' } },
            yaxis: { ...LAYOUT_BASE.yaxis, type: 'category' },
            margin: { ...LAYOUT_BASE.margin, l: 220 },
            height: 460,
          }}
          useResizeHandler
          style={{ width: '100%' }}
          config={{ displayModeBar: false }}
        />
        <p className="mt-3 text-sm text-text-muted">
          <span className="text-red-300">Red</span> bars increase predicted default risk,{' '}
          <span style={{ color: GREEN }}>green</span> bars reduce it.
        </p>
      </div>
    </div>
  )
}

const TABS = ['Model Performance', 'Risk Segmentation', 'Calibration', 'Risk Drivers'] as const
type Tab = (typeof TABS)[number]

function App() {
  const [tab, setTab] = useState<Tab>('Model Performance')

  return (
    <div className="min-h-screen bg-bg text-text">
      <div className="mx-auto max-w-6xl px-6 py-12">
        <p className="text-xs uppercase tracking-[0.2em] text-accent">Live Preview — Read-Only Snapshot</p>
        <h1 className="mt-2 font-serif text-3xl font-medium text-text sm:text-4xl">Credit Risk Scoring</h1>
        <p className="mt-3 max-w-3xl text-sm text-text-muted">
          Which credit card accounts will default next month, and how much bad debt concentrates in the riskiest
          borrowers? A credit-scorecard built on the real UCI "Default of Credit Card Clients" dataset (
          {meta.n_total.toLocaleString()} Taiwanese accounts) — feature-engineered utilization, payment-coverage, and
          delinquency-history signals, logistic regression + gradient boosting, and the Gini/KS/decile validation a
          retail bank's risk team actually uses. This is a self-directed project on public data, not a claim of
          professional risk-modeling employment. Static Vercel deployment of pre-computed results.
        </p>

        <div className="mt-6 grid grid-cols-2 gap-4 md:grid-cols-4">
          <Kpi label="Accounts" value={meta.n_total.toLocaleString()} />
          <Kpi label="Default rate" value={fmtPct(meta.default_rate_overall, 1)} />
          <Kpi label="ROC-AUC (champion)" value={metrics.gradient_boosting.roc_auc.toFixed(3)} />
          <Kpi label="Top-decile default capture" value={fmtPct(topDecileCapture, 1)} />
        </div>

        <div className="mt-8 flex flex-wrap gap-6 border-b border-border">
          {TABS.map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={`pb-3 text-sm transition-colors ${tab === t ? 'border-b-2 border-accent text-accent' : 'text-text-muted hover:text-text'}`}
            >
              {t}
            </button>
          ))}
        </div>

        <div className="mt-6">
          {tab === 'Model Performance' && <ModelPerformanceTab />}
          {tab === 'Risk Segmentation' && <RiskSegmentationTab />}
          {tab === 'Calibration' && <CalibrationTab />}
          {tab === 'Risk Drivers' && <RiskDriversTab />}
        </div>

        <footer className="mt-16 border-t border-border pt-6 text-xs text-text-muted">
          <p className="mb-2">
            UCI "Default of Credit Card Clients" dataset (ID 350), {meta.n_total.toLocaleString()} real accounts —
            stratified {Math.round((1 - meta.test_size) * 100)}/{Math.round(meta.test_size * 100)} train/test split,
            random seed {meta.random_state}. {meta.n_features_engineered} engineered features from repayment history,
            utilization, and payment-coverage ratios.
          </p>
          <a href="https://github.com/ujwal123ojaswi-star/credit-risk-scoring" className="text-accent hover:underline">
            View source on GitHub
          </a>
        </footer>
      </div>
    </div>
  )
}

export default App
