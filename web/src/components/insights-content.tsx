import Image from "next/image";
import { Icon } from "@/components/icons";
import { SegmentDistribution } from "@/components/segment-distribution";
import { ChartFrame } from "@/components/chart-frame";
import { InsightsReportExport } from "@/components/insights-report-export";
import { anomalyEvaluation, anomalyResults, customerSegments, driftResults, recommenderResults } from "@/lib/insights-data";
import { formatPercent } from "@/lib/format";
import { withBasePath } from "@/lib/paths";
import { MoreInsightsDetails } from "@/components/activity-logs-viewer";

export function InsightsContent() {
  const totalCustomers = customerSegments.reduce((sum, segment) => sum + segment.customers, 0);
  return (
    <div className="page-stack">
      <section className="page-intro page-intro-row">
        <div>
          <span className="eyebrow">Part C · Offline project analysis</span>
          <h1>Customer intelligence</h1>
          <p>Verified results from the saved project reports. These findings are historical analysis, not live API predictions.</p>
        </div>
        <div className="insights-intro-actions"><span className="offline-label"><span className="status-dot status-offline" />Offline analysis</span><InsightsReportExport /></div>
      </section>

      <nav className="insights-tabs" aria-label="Customer intelligence sections">
        <a href="#insights-overview">Overview</a>
        <a href="#segments">Segmentation</a>
        <a href="#anomalies">Anomalies</a>
        <a href="#recommendations">Recommendations</a>
        <a href="#drift">Drift monitoring</a>
      </nav>

      <section id="insights-overview" className="metric-strip">
        <article className="metric-card"><span>Customers segmented</span><strong>{totalCustomers.toLocaleString("en-IN")}</strong><small>K-Means · selected K = 3</small></article>
        <article className="metric-card"><span>Anomalies reviewed</span><strong>{anomalyEvaluation.labelledAnomalies}</strong><small>Labelled injected orders</small></article>
        <article className="metric-card"><span>Restaurant ratings</span><strong>{recommenderResults.ratings.toLocaleString("en-IN")}</strong><small>From {recommenderResults.users.toLocaleString("en-IN")} users</small></article>
      </section>

      <section id="segments" className="content-section">
        <div className="section-heading">
          <div><span className="eyebrow">Segments</span><h2>Three distinct order patterns</h2></div>
          <span className="source-note">{totalCustomers.toLocaleString("en-IN")} customer profiles · report: Part C</span>
        </div>
        <SegmentDistribution />
        <div className="segment-grid">
          {customerSegments.map((segment, index) => (
            <article className="surface-card segment-card" key={segment.id}>
              <div className="segment-card-top"><span className={"segment-index segment-index-" + index}>{String(index + 1).padStart(2, "0")}</span><Image className="segment-sticker" src={withBasePath(`/mascots/mascot-${index + 5}.webp`)} alt="" width={48} height={58} /><strong>{segment.customers.toLocaleString("en-IN")}<small> customers</small></strong></div>
              <h3>{segment.title}</h3>
              <p>{segment.profile}</p>
              <div className="segment-bar" role="img" aria-label={segment.customers + " customers, " + formatPercent(segment.customers / totalCustomers) + " of the analyzed set"}>
                <span style={{ width: formatPercent(segment.customers / totalCustomers) }} />
              </div>
              <div className="segment-meta"><span>{formatPercent(segment.customers / totalCustomers)} of set</span><span>Mean order value ₹{segment.orderValue.toFixed(2)}</span></div>
              <div className="segment-stat-grid" aria-label="Segment profile statistics">
                <div><span>Orders / month</span><strong>{segment.orderFrequency.toFixed(3)}</strong></div>
                <div><span>Promo share</span><strong>{(segment.promoShare * 100).toFixed(2)}%</strong></div>
                <div><span>Late-night share</span><strong>{(segment.lateNightShare * 100).toFixed(2)}%</strong></div>
              </div>
              <div className="recommendation-note"><Icon name="spark" size={16} /><p>{segment.action}</p></div>
            </article>
          ))}
        </div>
      </section>

      <section id="anomalies" className="content-section">
        <div className="section-heading">
          <div><span className="eyebrow">Anomaly detection</span><h2>Methods tested on the labelled set</h2></div>
          <span className="status-tag">Offline · {anomalyEvaluation.totalOrders.toLocaleString("en-IN")} orders</span>
        </div>
        <div className="surface-card table-card">
          <p className="table-intro">The report compared three methods against {anomalyEvaluation.labelledAnomalies} labelled injected anomalies after fitting. The Z-score result is strongest on this synthetic set; that does not guarantee the same performance on new production data.</p>
          <div className="table-scroll">
            <table>
              <thead><tr><th>Method</th><th>Flagged</th><th>True positives</th><th>False positives</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
              <tbody>{anomalyResults.map((row) => (
                <tr key={row.method}>
                  <th scope="row">{row.method}</th><td>{row.flagged}</td><td>{row.truePositives}</td><td>{row.falsePositives}</td>
                  <td>{row.precision.toFixed(4)}</td><td>{row.recall.toFixed(4)}</td><td>{row.f1.toFixed(4)}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
          <div className="method-note"><strong>Recommended review queue</strong><span>Z-score flags {anomalyResults[0].flagged} of {anomalyEvaluation.totalOrders.toLocaleString("en-IN")} rows ({formatPercent(anomalyResults[0].flagged / anomalyEvaluation.totalOrders)}). The report also notes that strong right skew can make a mean-and-standard-deviation threshold less reliable on other data.</span></div>
        </div>
        <ChartFrame
          title="Anomaly metric comparison"
          table={{
            caption: "Anomaly detection precision, recall and F1 by method",
            columns: ["Method", "Flagged", "Precision", "Recall", "F1"],
            rows: anomalyResults.map((row) => [row.method, row.flagged.toLocaleString("en-IN"), row.precision.toFixed(4), row.recall.toFixed(4), row.f1.toFixed(4)]),
          }}
        >
        <div className="surface-card anomaly-chart-card" aria-label="Anomaly metric comparison">
          <div className="anomaly-chart-heading"><div><span className="eyebrow">Model comparison</span><h3>Precision, recall and F1</h3></div><small>Offline · synthetic labelled set</small></div>
          <div className="anomaly-chart-grid">
            {anomalyResults.map((row) => (
              <article className="anomaly-chart-method" key={row.method}>
                <div className="anomaly-chart-method-heading"><strong>{row.method}</strong><span>{row.flagged.toLocaleString("en-IN")} flagged</span></div>
                {([["Precision", row.precision], ["Recall", row.recall], ["F1", row.f1]] as const).map(([label, value]) => (
                  <div className="anomaly-metric-row" key={label}>
                    <span>{label}</span><i><b style={{ width: formatPercent(value) }} /></i><strong>{value.toFixed(2)}</strong>
                  </div>
                ))}
              </article>
            ))}
          </div>
        </div>
        </ChartFrame>
      </section>

      <section id="recommendations" className="content-section recommender-section">
        <div className="section-heading">
          <div><span className="eyebrow">Restaurant recommendations</span><h2>Item-based collaborative filtering</h2></div>
          <span className="status-tag">Not exposed through the current API</span>
        </div>
        <div className="recommender-grid">
          <article className="surface-card recommender-copy">
            <span className="large-stat">{formatPercent(recommenderResults.sparsity)}</span>
            <strong>of possible user–restaurant ratings were unobserved</strong>
            <p>The recommender mean-centres ratings by user, then uses up to ten positively similar restaurants. The report tested 3,939 held-out ratings and found lower RMSE than the global-mean baseline.</p>
          </article>
          <ChartFrame
            title="Recommendation model RMSE comparison"
            table={{
              caption: "Test RMSE by model (lower is better)",
              columns: ["Model", "RMSE"],
              rows: [
                ["Global training mean", recommenderResults.globalMeanRmse.toFixed(6)],
                ["Item-based model", recommenderResults.itemBasedRmse.toFixed(6)],
              ],
            }}
          >
          <article className="surface-card rmse-card">
            <div className="rmse-row"><span>Global training mean</span><strong>{recommenderResults.globalMeanRmse.toFixed(6)}</strong></div>
            <div className="rmse-row rmse-row-active"><span>Item-based model</span><strong>{recommenderResults.itemBasedRmse.toFixed(6)}</strong></div>
            <div className="rmse-bars" role="img" aria-label={"RMSE comparison: global mean " + recommenderResults.globalMeanRmse.toFixed(6) + ", item-based " + recommenderResults.itemBasedRmse.toFixed(6) + "; lower is better"}>
              <div><span>Global mean</span><i><b style={{ width: "100%" }} /></i></div>
              <div><span>Item-based</span><i><b style={{ width: formatPercent(recommenderResults.itemBasedRmse / recommenderResults.globalMeanRmse) }} /></i></div>
            </div>
            <small>Test RMSE; lower is better. Historical project result, not a live recommendation.</small>
          </article>
          </ChartFrame>
        </div>
      </section>

      <section id="drift" className="surface-card drift-card">
        <div className="section-heading">
          <div><span className="eyebrow">Monitoring report</span><h2>Drift checks were offline</h2></div>
          <span className="status-tag">No monitoring endpoint</span>
        </div>
        <p>Recorded values from the project’s normal comparison and controlled-shift exercise. They are not a live drift reading.</p>
        <div className="drift-grid">
          <div><span>Normal maximum PSI</span><strong>{driftResults.normalMaximumPsi.toFixed(6)}</strong><small>Reported as no drift</small></div>
          <div><span>Shifted distance PSI</span><strong>{driftResults.shiftedDistancePsi.toFixed(4)}</strong><small>Controlled shift · significant</small></div>
          <div><span>Shifted weather PSI</span><strong>{driftResults.shiftedWeatherPsi.toFixed(4)}</strong><small>Controlled shift · significant</small></div>
        </div>
        <div className="status-footnote"><Icon name="wifi" size={16} />Live monitoring metrics are not exposed by the current FastAPI route list.</div>
      </section>

      <MoreInsightsDetails />
    </div>
  );
}
