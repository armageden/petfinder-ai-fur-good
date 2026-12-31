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

const CLOUD_GPU_PER_1K_MAU_USD = 18.0;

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
  const netPerDonor =
    rail === 'duitnow' ? avgGiftUsd : Math.max(0.01, avgGiftUsd * 0.97 - 0.22);

  const costTiers = [
    {
      name: 'PawTwin AI (Browser ONNX + Static CDN)',
      per1k: infraPer1k,
      highlight: true,
    },
    {
      name: 'Self-Hosted Cloud GPU (T4/L4 Autoscaled)',
      per1k: CLOUD_GPU_PER_1K_MAU_USD,
      highlight: false,
    },
    {
      name: 'Multimodal LLM API Wrapper',
      per1k: llmPer1k,
      highlight: false,
    },
  ].map((tier) => {
    const monthlyCost = (mau / 1000) * tier.per1k;
    const tierNet = gross - railFee - monthlyCost;
    const tierMargin = gross > 0 ? (tierNet / gross) * 100 : 0;
    const breakEvenDonors = Math.ceil(monthlyCost / netPerDonor);
    return { ...tier, monthlyCost, tierNet, tierMargin, breakEvenDonors };
  });

  const vision = manifest.summaries.vision_val;
  const vm = vision.val_metrics;
  const teacherRmse = vm.teacher_convnext_rmse;
  const modalityAblation = adoptionModel.cv_metrics.modality_ablation;
  const qwk = adoptionModel.cv_metrics.qwk_5class_adoption_speed;

  return (
    <div className="stack">
      <section className="panel stack" aria-label="Unit economics simulator">
        <div className="row-between">
          <div>
            <h2 className="section-title">Unit economics simulator</h2>
            <p className="muted" style={{ marginTop: 4 }}>
              Compare browser-native ONNX + static CDN hosting (${infraPer1k.toFixed(2)} / 1k MAU)
              against self-hosted GPU (${CLOUD_GPU_PER_1K_MAU_USD.toFixed(2)} / 1k MAU) and a
              typical multimodal LLM wrapper (${llmPer1k.toFixed(2)} / 1k MAU).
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
            <div className="stat-label">PawTwin AI infra + inference</div>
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

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Architecture</th>
                <th>Monthly Cost</th>
                <th>Break-Even Donors/Mo</th>
                <th>Net to Shelters</th>
                <th>Net Margin %</th>
              </tr>
            </thead>
            <tbody>
              {costTiers.map((tier) => (
                <tr key={tier.name} className={tier.highlight ? 'highlight-row' : undefined}>
                  <td>
                    {tier.highlight ? <strong>{tier.name}</strong> : tier.name}
                  </td>
                  <td>${tier.monthlyCost.toFixed(2)}</td>
                  <td>{tier.breakEvenDonors.toLocaleString()}</td>
                  <td>${tier.tierNet.toFixed(0)}</td>
                  <td>{tier.tierMargin.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="grid-equal">
        <section className="panel stack">
          <div className="row-between">
            <h3 className="subsection-title">Model 1 CV — RescuerID-grouped leakage audit</h3>
            {qwk !== undefined && (
              <span className="badge badge-pine">5-class QWK: {qwk.toFixed(4)}</span>
            )}
          </div>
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
            Naive leaky StratifiedKFold AUC:{' '}
            {adoptionModel.cv_metrics.naive_leaky_stratified_auc.toFixed(4)} (inflation:{' '}
            {adoptionModel.cv_metrics.rescuer_leakage_inflation >= 0 ? '+' : ''}
            {adoptionModel.cv_metrics.rescuer_leakage_inflation.toFixed(4)} AUC).
          </div>
          {modalityAblation && (
            <div className="stack" style={{ gap: 6 }}>
              <div className="subsection-title">Modality ablation (RescuerID-grouped)</div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Modality stage</th>
                      <th>ROC AUC</th>
                      <th>PR AUC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(modalityAblation).map(([stage, m]) => (
                      <tr key={stage}>
                        <td>{stage}</td>
                        <td>{m.roc_auc.toFixed(4)}</td>
                        <td>{m.pr_auc.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>

        <section className="panel stack">
          <h3 className="subsection-title">Model 2 Vision Audit &amp; Distillation Pareto</h3>
          <p className="small muted">
            Backbone: <code>{vision.backbone}</code> · Norm:{' '}
            <code>{vision.normalization ?? 'minus_one_one'}</code> · ONNX:{' '}
            <strong>{vision.onnx_size_mb.toFixed(2)} MB</strong> · CPU latency:{' '}
            <strong>{vision.cpu_single_image_latency_ms} ms</strong>
          </p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Benchmark</th>
                  <th>RMSE</th>
                  <th>Notes</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Mean baseline</td>
                  <td>{vm.mean_baseline_rmse.toFixed(4)}</td>
                  <td className="small muted">Global train mean</td>
                </tr>
                <tr>
                  <td>Ridge (oracle 12 traits)</td>
                  <td>{vm.ridge_on_oracle_traits_rmse.toFixed(4)}</td>
                  <td className="small muted">Upper-bound trait labels</td>
                </tr>
                {teacherRmse !== undefined && (
                  <tr>
                    <td>ConvNeXt-Tiny Teacher (GPU)</td>
                    <td>{teacherRmse.toFixed(4)}</td>
                    <td className="small muted">~110 MB server model</td>
                  </tr>
                )}
                <tr className="highlight-row">
                  <td>
                    <strong>ONNX Student (Browser)</strong>
                  </td>
                  <td>
                    <strong>{vm.onnx_cnn_rmse.toFixed(4)}</strong>
                  </td>
                  <td className="small muted">
                    {teacherRmse !== undefined
                      ? `${(110 / Math.max(0.1, vision.onnx_size_mb)).toFixed(0)}x smaller`
                      : `${vision.onnx_size_mb.toFixed(2)} MB edge model`}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          <p className="small muted">
            12-trait macro ROC AUC: <strong>{vm.traits_macro_roc_auc.toFixed(4)}</strong> · Non-pet
            OOD ROC AUC: <strong>{vm.pet_ood_roc_auc.toFixed(4)}</strong> · dHash clusters:{' '}
            {vision.n_phash_clusters.toLocaleString()} / {vision.n_images.toLocaleString()} images.
          </p>

          <h3 className="subsection-title" style={{ marginTop: 4 }}>
            Artifact integrity &amp; bundle budget
          </h3>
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
            Fraud guard CV ROC AUC: {fraudModel.cv_metrics.lightgbm_combined.roc_auc.toFixed(4)}.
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
