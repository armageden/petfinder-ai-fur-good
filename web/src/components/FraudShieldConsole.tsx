import { useMemo, useState } from 'react';
import { predictFraudFromJson } from '../ml/lgbm';
import { runVisionInference, solveHashcashPoW } from '../ml/vision';
import type { FraudModelArtifact, ShelterTwinIndex } from '../ml/types';

interface FraudShieldConsoleProps {
  fraudModel: FraudModelArtifact;
  twinIndex: ShelterTwinIndex;
  onnxUrl: string;
  normalization?: 'imagenet' | 'minus_one_one';
}

const PRESETS: Record<string, { label: string; vec: number[] }> = {
  legit: {
    label: 'Legitimate Rescuer',
    vec: [0.45, 26, 0.04, 0, 1.0, 4.2, 1, 240, 2.5, 0.85, 160, 3.6, 0.12],
  },
  stolen: {
    label: 'Recycled Stolen Photo',
    vec: [0.98, 1, 0.15, 1, 3.8, 2.4, 9, 2, 4.5, 0.6, 140, 2.8, 0.35],
  },
  ood: {
    label: 'Non-Pet OOD Upload',
    vec: [0.72, 14, 0.88, 0, 2.6, 2.8, 4, 8, 6.0, 0.5, 110, 2.5, 0.35],
  },
  bot: {
    label: 'Automated Bot Burst',
    vec: [0.62, 22, 0.08, 0, 1.1, 3.7, 6, 3, 35, 0.09, 18, 0.6, 0.92],
  },
};

export function FraudShieldConsole({
  fraudModel,
  twinIndex,
  onnxUrl,
  normalization = 'minus_one_one',
}: FraudShieldConsoleProps) {
  const [vec, setVec] = useState<number[]>(PRESETS.legit.vec);
  const [activePreset, setActivePreset] = useState('legit');
  const [dedupInfo, setDedupInfo] = useState<string | null>(null);
  const [powStatus, setPowStatus] = useState<string | null>(null);
  const [powRunning, setPowRunning] = useState(false);

  const fraudProb = useMemo(() => predictFraudFromJson(fraudModel, vec), [fraudModel, vec]);
  const blockThr = fraudModel.thresholds.block_1pct_fpr;
  const challengeThr = fraudModel.thresholds.challenge_soft;

  const decision =
    fraudProb >= blockThr ? 'Block' : fraudProb >= challengeThr ? 'Soft PoW Challenge' : 'Allow';
  const decisionBadge =
    decision === 'Block'
      ? 'badge-crimson'
      : decision === 'Soft PoW Challenge'
        ? 'badge-amber'
        : 'badge-pine';

  const base = import.meta.env.BASE_URL || './';
  const dupSampleUrl = `${base.endsWith('/') ? base : `${base}/`}samples/sample_duplicate_scam.jpg`;
  const evasion = fraudModel.cv_metrics.evasion_stress_test;

  const updateIndex = (idx: number, value: number) => {
    setActivePreset('custom');
    setVec((prev) => prev.map((v, i) => (i === idx ? value : v)));
  };

  const runDuplicatePhotoCheck = async () => {
    setDedupInfo('Checking 64-bit dHash and ONNX 128-d embedding against shelter catalog...');
    try {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('Could not load duplicate scam sample.'));
        img.src = dupSampleUrl;
      });
      const analysis = await runVisionInference(img, twinIndex, onnxUrl, normalization);
      const bestCosine = analysis.maxCatalogCosine;
      const bestDist = analysis.minCatalogHamming;
      const bestPet = analysis.topTwins[0]?.pet.pet_id ?? 'catalog';
      const flagged = bestDist <= 10 || bestCosine >= 0.94;
      setDedupInfo(
        `dHash ${analysis.dhash64} vs ${bestPet}: Hamming ${bestDist} bits, max embedding cosine ${bestCosine.toFixed(3)} (${
          flagged ? 'MATCH — flagged as recycled photo' : 'unique'
        }).`
      );
      setActivePreset('custom');
      setVec((prev) => {
        const next = [...prev];
        next[0] = Math.min(1, Number(bestCosine.toFixed(2)));
        next[1] = bestDist;
        next[2] = Number(analysis.petOodProb.toFixed(2));
        if (flagged) {
          next[6] = 7;
          next[7] = 2;
        }
        return next;
      });
    } catch (err) {
      setDedupInfo(err instanceof Error ? err.message : 'Duplicate check failed.');
    }
  };

  const runPowChallenge = async () => {
    setPowRunning(true);
    setPowStatus('Solving SHA-256 12-leading-zero-bit Proof-of-Work in browser...');
    try {
      const res = await solveHashcashPoW(`pawtwin:${Date.now()}`, 12);
      setPowStatus(
        `Solved nonce ${res.nonce} in ${res.solveMs.toFixed(0)} ms (sha256: ${res.hashHex.slice(0, 14)}...).`
      );
      updateIndex(10, Math.round(res.solveMs));
    } finally {
      setPowRunning(false);
    }
  };

  return (
    <div className="grid-2">
      <section className="panel stack" aria-label="Fraud signal controls">
        <div>
          <h2 className="section-title">Scam &amp; bot shield</h2>
          <p className="muted" style={{ marginTop: 6 }}>
            Model 3 combines visual deduplication signals with behavioral velocity to protect
            shelters at a 1% false-positive ceiling.
          </p>
          {fraudModel.visual_benchmark_source && (
            <p className="small muted" style={{ marginTop: 4 }}>
              Visual benchmark: <code>{fraudModel.visual_benchmark_source}</code>
            </p>
          )}
        </div>

        <div className="row">
          {Object.entries(PRESETS).map(([key, preset]) => (
            <button
              key={key}
              type="button"
              className={`btn ${activePreset === key ? 'btn-pine' : 'btn-outline'}`}
              onClick={() => {
                setActivePreset(key);
                setVec(preset.vec);
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <div className="stack" style={{ gap: 12 }}>
          <div className="slider-row">
            <label htmlFor="s-cos">Max catalog embedding cosine</label>
            <strong>{vec[0].toFixed(2)}</strong>
            <input
              id="s-cos"
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={vec[0]}
              onChange={(e) => updateIndex(0, Number(e.target.value))}
            />
          </div>
          <div className="slider-row">
            <label htmlFor="s-dhash">Min dHash Hamming distance (bits)</label>
            <strong>{vec[1].toFixed(0)}</strong>
            <input
              id="s-dhash"
              type="range"
              min={0}
              max={48}
              step={1}
              value={vec[1]}
              onChange={(e) => updateIndex(1, Number(e.target.value))}
            />
          </div>
          <div className="slider-row">
            <label htmlFor="s-ood">Non-pet OOD probability</label>
            <strong>{vec[2].toFixed(2)}</strong>
            <input
              id="s-ood"
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={vec[2]}
              onChange={(e) => updateIndex(2, Number(e.target.value))}
            />
          </div>
          <div className="slider-row">
            <label htmlFor="s-apm">Actions per minute</label>
            <strong>{vec[8].toFixed(1)}</strong>
            <input
              id="s-apm"
              type="range"
              min={0.5}
              max={60}
              step={0.5}
              value={vec[8]}
              onChange={(e) => updateIndex(8, Number(e.target.value))}
            />
          </div>
          <div className="slider-row">
            <label htmlFor="s-burst">Session burst ratio</label>
            <strong>{vec[12].toFixed(2)}</strong>
            <input
              id="s-burst"
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={vec[12]}
              onChange={(e) => updateIndex(12, Number(e.target.value))}
            />
          </div>
        </div>

        <div className="row">
          <button
            type="button"
            className="btn btn-outline"
            onClick={() => void runDuplicatePhotoCheck()}
          >
            Test Duplicate Scam Photo
          </button>
          <button
            type="button"
            className="btn btn-amber"
            disabled={powRunning}
            onClick={() => void runPowChallenge()}
          >
            {powRunning ? 'Solving PoW...' : 'Run SHA-256 PoW Challenge'}
          </button>
        </div>

        {dedupInfo && <div className="alert alert-amber small">{dedupInfo}</div>}
        {powStatus && <div className="alert alert-pine small">{powStatus}</div>}
      </section>

      <section className="panel stack" aria-label="Fraud evaluation output">
        <div className="row-between">
          <span className="subsection-title">Live edge/browser verdict</span>
          <span className={`badge ${decisionBadge}`}>{decision}</span>
        </div>

        <div className="stat-strip">
          <div className="stat-box">
            <div className="stat-label">Fraud probability</div>
            <div className="stat-value">{(fraudProb * 100).toFixed(1)}%</div>
          </div>
          <div className="stat-box">
            <div className="stat-label">Challenge threshold</div>
            <div className="stat-value">{(challengeThr * 100).toFixed(1)}%</div>
          </div>
          <div className="stat-box">
            <div className="stat-label">1% FPR block cutoff</div>
            <div className="stat-value">{(blockThr * 100).toFixed(1)}%</div>
          </div>
        </div>

        <div className="bar-track" style={{ height: 12 }}>
          <div
            className={`bar-fill${
              decision === 'Block' ? ' crimson' : decision === 'Soft PoW Challenge' ? ' amber' : ''
            }`}
            style={{ width: `${Math.min(100, Math.round(fraudProb * 100))}%` }}
          />
        </div>

        <div className="panel-tint stack" style={{ gap: 8 }}>
          <div className="subsection-title">Feature-group ablation (5-fold CV)</div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Signal group</th>
                  <th>ROC AUC</th>
                  <th>Recall @ 1% FPR</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Visual deduplication only</td>
                  <td>{fraudModel.cv_metrics.ablation_visual_dedup_only.roc_auc.toFixed(4)}</td>
                  <td>
                    {(
                      fraudModel.cv_metrics.ablation_visual_dedup_only.recall_at_1pct_fpr * 100
                    ).toFixed(1)}
                    %
                  </td>
                </tr>
                <tr>
                  <td>Behavioral velocity only</td>
                  <td>{fraudModel.cv_metrics.ablation_behavioral_only.roc_auc.toFixed(4)}</td>
                  <td>
                    {(
                      fraudModel.cv_metrics.ablation_behavioral_only.recall_at_1pct_fpr * 100
                    ).toFixed(1)}
                    %
                  </td>
                </tr>
                <tr>
                  <td>
                    <strong>Combined LightGBM</strong>
                  </td>
                  <td>
                    <strong>{fraudModel.cv_metrics.lightgbm_combined.roc_auc.toFixed(4)}</strong>
                  </td>
                  <td>
                    <strong>
                      {(
                        (fraudModel.cv_metrics.lightgbm_combined.recall_at_1pct_fpr ?? 0) * 100
                      ).toFixed(1)}
                      %
                    </strong>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel-tint stack" style={{ gap: 8 }}>
          <div className="subsection-title">Adversarial slow-bot evasion stress test</div>
          {evasion ? (
            <div className="stat-strip">
              <div className="stat-box">
                <div className="stat-label">Without PoW</div>
                <div className="stat-value">
                  {(evasion.slow_bot_recall_without_pow * 100).toFixed(1)}%
                </div>
              </div>
              <div className="stat-box">
                <div className="stat-label">With SHA-256 PoW</div>
                <div className="stat-value">
                  {(evasion.slow_bot_recall_with_pow * 100).toFixed(1)}%
                </div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Recall gain</div>
                <div className="stat-value">
                  +
                  {(
                    (evasion.slow_bot_recall_with_pow - evasion.slow_bot_recall_without_pow) *
                    100
                  ).toFixed(1)}{' '}
                  pp
                </div>
              </div>
            </div>
          ) : (
            <p className="small muted">
              Currently displaying v1 synthetic behavioral baseline (AUC{' '}
              {fraudModel.cv_metrics.lightgbm_combined.roc_auc.toFixed(4)} is unrealistically
              separable). v2 artifacts add real cropped/re-saved PetFinder stolen-photo positives vs
              nearest-neighbor legitimate hard negatives and this slow-bot PoW evasion benchmark.
            </p>
          )}
        </div>
      </section>
    </div>
  );
}
