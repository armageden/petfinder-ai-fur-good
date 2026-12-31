import { useState } from 'react';
import type {
  AdoptionModelArtifact,
  ArtifactManifest,
  FraudModelArtifact,
  UnitEconomicsArtifact,
} from '../ml/types';

interface AuditAndEconomicsProps {
  manifest: ArtifactManifest;
  adoptionModel: AdoptionModelArtifact;
  fraudModel: FraudModelArtifact;
  economics: UnitEconomicsArtifact;
}

export function AuditAndEconomics({
  manifest,
  adoptionModel,
  fraudModel,
  economics,
}: AuditAndEconomicsProps) {
  const [mau, setMau] = useState(10000);
  const [convPct, setConvPct] = useState(3.5);
  const [avgGiftUsd, setAvgGiftUsd] = useState(5.0);
  const [rail, setRail] = useState<'duitnow' | 'stripe'>('duitnow');

  const infraPer1k = economics.monthly_cost_per_1k_mau_usd.total_usd;
  const llmPer1k = economics.monthly_cost_per_1k_mau_usd.typical_llm_api_competitor_usd;
  const monthlyInfra = (mau / 1000) * infraPer1k;
  const monthlyLlm = (mau / 1000) * llmPer1k;
  const donors = mau * (convPct / 100);
  const gross = donors * avgGiftUsd;
  const railFee = rail === 'duitnow' ? 0 : gross * 0.03 + donors * 0.22;
  const net = gross - railFee - monthlyInfra;
  const netMargin = gross > 0 ? (net / gross) * 100 : 0;

  return (
    <div className="stack">
      <section className="panel stack" aria-label="Unit economics simulator">
        <div className="row-between">
          <div>
            <h2 className="section-title">Unit economics simulator</h2>
            <p className="muted" style={{ marginTop: 4 }}>
              Compare browser-native ONNX + static CDN hosting (${infraPer1k.toFixed(2)} / 1k MAU)
              against a typical multimodal LLM wrapper (${llmPer1k.toFixed(2)} / 1k MAU).
            </p>
          </div>
          <span className="badge badge-pine">
            {economics.monthly_cost_per_1k_mau_usd.cost_reduction_factor}x lower cost
          </span>
        </div>

        <div className="field-grid">
          <div className="slider-row">
            <label htmlFor="e-mau">Monthly active users (MAU)</label>
            <strong>{mau.toLocaleString()}</strong>
            <input
              id="e-mau"
              type="range"
              min={1000}
              max={100000}
              step={1000}
              value={mau}
              onChange={(e) => setMau(Number(e.target.value))}
            />
          </div>
          <div className="slider-row">
            <label htmlFor="e-conv">Donor conversion rate (%)</label>
            <strong>{convPct.toFixed(1)}%</strong>
            <input
              id="e-conv"
              type="range"
              min={0.5}
              max={10}
              step={0.5}
              value={convPct}
              onChange={(e) => setConvPct(Number(e.target.value))}
            />
          </div>
          <div className="slider-row">
            <label htmlFor="e-gift">Average donation (USD)</label>
            <strong>${avgGiftUsd.toFixed(2)}</strong>
            <input
              id="e-gift"
              type="range"
              min={2}
              max={20}
              step={0.5}
              value={avgGiftUsd}
              onChange={(e) => setAvgGiftUsd(Number(e.target.value))}
            />
          </div>
          <div className="row">
            <button
              type="button"
              className={`btn ${rail === 'duitnow' ? 'btn-pine' : 'btn-outline'}`}
              onClick={() => setRail('duitnow')}
            >
              DuitNow QR (0% NGO)
            </button>
            <button
              type="button"
              className={`btn ${rail === 'stripe' ? 'btn-pine' : 'btn-outline'}`}
              onClick={() => setRail('stripe')}
            >
              Stripe MY (3% + RM 1)
            </button>
          </div>
        </div>

        <div className="stat-strip">
          <div className="stat-box">
            <div className="stat-label">Gross raised / month</div>
            <div className="stat-value">${gross.toFixed(0)}</div>
          </div>
          <div className="stat-box">
            <div className="stat-label">FurFund infra + inference</div>
            <div className="stat-value">${monthlyInfra.toFixed(2)}</div>
          </div>
          <div className="stat-box">
            <div className="stat-label">LLM competitor infra</div>
            <div className="stat-value">${monthlyLlm.toFixed(0)}</div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Net to shelters ({netMargin.toFixed(1)}%)</div>
            <div className="stat-value">${net.toFixed(0)}</div>
          </div>
        </div>
      </section>

      <div className="grid-equal">
        <section className="panel stack">
          <h3 className="subsection-title">Model 1 CV — RescuerID-grouped leakage audit</h3>
          <p className="small muted">{adoptionModel.cv_metrics.cv_scheme}</p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>ROC AUC</th>
                  <th>Brier</th>
                  <th>ECE (10-bin)</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ['Dummy prior', adoptionModel.cv_metrics.dummy],
                  ['Logistic regression', adoptionModel.cv_metrics.logistic_regression],
                  ['LightGBM (raw)', adoptionModel.cv_metrics.lightgbm_raw],
                  ['LightGBM + Isotonic', adoptionModel.cv_metrics.lightgbm_isotonic_calibrated],
                ].map(([label, m]) => {
                  const bm = m as AdoptionModelArtifact['cv_metrics']['dummy'];
                  return (
                    <tr key={String(label)}>
                      <td>{String(label)}</td>
                      <td>{bm.roc_auc.toFixed(4)}</td>
                      <td>{(bm.brier_score ?? 0).toFixed(4)}</td>
                      <td>{(bm.ece_10bin ?? 0).toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="alert alert-amber small">
            Naive leaky StratifiedKFold AUC: {adoptionModel.cv_metrics.naive_leaky_stratified_auc.toFixed(4)}{' '}
            (inflation:{' '}
            {adoptionModel.cv_metrics.rescuer_leakage_inflation >= 0 ? '+' : ''}
            {adoptionModel.cv_metrics.rescuer_leakage_inflation.toFixed(4)} AUC).
          </div>
        </section>

        <section className="panel stack">
          <h3 className="subsection-title">Artifact integrity &amp; bundle budget</h3>
          <p className="small muted">
            Browser bundle: <strong>{manifest.browser_bundle_total_mb.toFixed(3)} MB</strong> /{' '}
            {manifest.browser_bundle_budget_mb.toFixed(1)} MB limit · Origin:{' '}
            <code>{manifest.artifact_origin}</code>
          </p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>File</th>
                  <th>Size</th>
                  <th>SHA256</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(manifest.artifacts).map(([name, info]) => (
                  <tr key={name}>
                    <td>{name}</td>
                    <td>{info.size_mb.toFixed(3)} MB</td>
                    <td className="hash-short">{info.sha256.slice(0, 12)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="small muted">
            Fraud guard CV ROC AUC: {fraudModel.cv_metrics.lightgbm_combined.roc_auc.toFixed(4)} ·
            Vision ONNX CPU latency: {manifest.summaries.vision_val.cpu_single_image_latency_ms} ms.
          </p>
        </section>
      </div>

      <section className="panel stack">
        <h3 className="subsection-title">AIPW observational uplift (with confounding disclosure)</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Intervention</th>
                <th>Cost (RM)</th>
                <th>Risk reduction (pp)</th>
                <th>95% cluster CI</th>
                <th>Per RM 10</th>
              </tr>
            </thead>
            <tbody>
              {adoptionModel.aipw_uplift.map((u) => (
                <tr key={u.intervention}>
                  <td>{u.label}</td>
                  <td>{u.estimated_cost_rm.toFixed(0)}</td>
                  <td>
                    {u.risk_reduction === null
                      ? 'Insufficient overlap'
                      : `${(u.risk_reduction * 100).toFixed(2)} pp`}
                  </td>
                  <td>
                    {u.ci95_low === null || u.ci95_high === null
                      ? '—'
                      : `[${(u.ci95_low * 100).toFixed(1)}, ${(u.ci95_high * 100).toFixed(1)}]`}
                  </td>
                  <td>
                    {u.risk_reduction_per_10_rm === null
                      ? 'Free / N/A'
                      : `${(u.risk_reduction_per_10_rm * 100).toFixed(2)} pp`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="small muted">
          All uplift numbers are observational AIPW estimates clustered by RescuerID. Well-funded
          shelters may both sterilize pets and adopt them faster independently.
        </p>
      </section>
    </div>
  );
}
