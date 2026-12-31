import { useMemo, useState } from 'react';
import { extractAdoptionFeaturesForModel, predictAdoptionFromJson } from '../ml/lgbm';
import type { AdoptionInput, AdoptionModelArtifact } from '../ml/types';

interface ListingWidgetSandboxProps {
  adoptionModel: AdoptionModelArtifact;
  embedOnly?: boolean;
}

const DEFAULT_PET: AdoptionInput = {
  Type: 1,
  Age: 42,
  Breed1: 307,
  Breed2: 0,
  Gender: 2,
  MaturitySize: 2,
  FurLength: 1,
  Vaccinated: 2,
  Dewormed: 2,
  Sterilized: 2,
  Health: 2,
  Quantity: 1,
  Fee: 50,
  PhotoAmt: 1,
  VideoAmt: 0,
  Description: 'Urgent vet medical care needed for rescued stray waiting over 3 months.',
};

export function ListingWidgetSandbox({
  adoptionModel,
  embedOnly = false,
}: ListingWidgetSandboxProps) {
  const [pet, setPet] = useState<AdoptionInput>(DEFAULT_PET);
  const [pledgedRm, setPledgedRm] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);

  const prediction = useMemo(() => {
    const feats = extractAdoptionFeaturesForModel(pet, adoptionModel);
    return predictAdoptionFromJson(adoptionModel, feats);
  }, [adoptionModel, pet]);

  const riskPct = prediction.calibratedProb * 100;
  const urgencyLabel =
    riskPct >= 55 ? 'High wait risk' : riskPct >= 30 ? 'Moderate wait risk' : 'Likely fast adoption';
  const urgencyBadge =
    riskPct >= 55 ? 'badge-crimson' : riskPct >= 30 ? 'badge-amber' : 'badge-pine';

  const milestoneRows = useMemo(
    () =>
      adoptionModel.aipw_uplift.filter((u) =>
        ['sterilized_yes', 'vaccinated_yes', 'dewormed_yes'].includes(u.intervention)
      ),
    [adoptionModel]
  );

  const embedSnippet = `<iframe
  src="${typeof window !== 'undefined' ? window.location.origin + window.location.pathname : 'https://example.github.io/petfinder-ai-fur-good/'}?embed=widget"
  title="FurFund AI Care-Funding Bar"
  style="width:100%;max-width:720px;height:210px;border:0;border-radius:10px;"
  loading="lazy"
></iframe>`;

  const widgetBar = (
    <div className="widget-bar stack" style={{ gap: 12 }}>
      <div className="row-between">
        <div>
          <strong style={{ fontFamily: 'var(--font-serif)', fontSize: 20 }}>
            Care micro-sponsorship bar
          </strong>
          <p className="small muted">
            Model 1 calibrated P(&gt;100 days unadopted): <strong>{riskPct.toFixed(1)}%</strong> (raw{' '}
            {(prediction.rawProb * 100).toFixed(1)}%)
          </p>
        </div>
        <span className={`badge ${urgencyBadge}`}>{urgencyLabel}</span>
      </div>

      <div className="bar-track" style={{ height: 10 }}>
        <div
          className={`bar-fill${riskPct >= 55 ? ' crimson' : riskPct >= 30 ? ' amber' : ''}`}
          style={{ width: `${Math.min(100, Math.round(riskPct))}%` }}
        />
      </div>

      <div className="row">
        {milestoneRows.map((m) => {
          const reductionLabel =
            m.risk_reduction === null
              ? 'Est. overlap limited'
              : `${m.risk_reduction >= 0 ? '-' : '+'}${Math.abs(m.risk_reduction * 100).toFixed(1)} pp wait risk`;
          return (
            <button
              key={m.intervention}
              type="button"
              className="btn btn-outline"
              style={{ textAlign: 'left', padding: '8px 12px' }}
              onClick={() => setPledgedRm(m.estimated_cost_rm)}
            >
              <div style={{ fontWeight: 600 }}>
                {m.label} · RM {m.estimated_cost_rm}
              </div>
              <div className="small muted" style={{ fontWeight: 400 }}>
                {reductionLabel}
              </div>
            </button>
          );
        })}
      </div>

      {pledgedRm !== null && (
        <div className="alert alert-pine small">
          Simulated pledge recorded: RM {pledgedRm}. Zero real charges processed.
        </div>
      )}
    </div>
  );

  if (embedOnly) {
    return (
      <div className="embed-shell stack">
        {widgetBar}
        <p className="small muted">
          Sandbox embed mode (synthetic/starter data only; zero calls to live PetFinder.my).
        </p>
      </div>
    );
  }

  return (
    <div className="grid-2">
      <section className="panel stack" aria-label="Synthetic listing controls">
        <div>
          <h2 className="section-title">PetFinder listing sandbox</h2>
          <p className="muted" style={{ marginTop: 6 }}>
            Edit a synthetic listing profile to watch Model 1 (pure-JSON LightGBM + isotonic
            calibrator) recompute long-stay risk and care milestones with zero backend calls.
          </p>
        </div>

        <div className="field-grid">
          <div className="field">
            <label htmlFor="pet-type">Species</label>
            <select
              id="pet-type"
              value={pet.Type}
              onChange={(e) => setPet({ ...pet, Type: Number(e.target.value) })}
            >
              <option value={1}>Dog</option>
              <option value={2}>Cat</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-age">Age (months)</label>
            <input
              id="pet-age"
              type="number"
              min={1}
              max={240}
              value={pet.Age}
              onChange={(e) => setPet({ ...pet, Age: Number(e.target.value) || 0 })}
            />
          </div>
          <div className="field">
            <label htmlFor="pet-sterilized">Sterilized</label>
            <select
              id="pet-sterilized"
              value={pet.Sterilized}
              onChange={(e) => setPet({ ...pet, Sterilized: Number(e.target.value) })}
            >
              <option value={1}>Yes</option>
              <option value={2}>No</option>
              <option value={3}>Not sure</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-vaccinated">Vaccinated</label>
            <select
              id="pet-vaccinated"
              value={pet.Vaccinated}
              onChange={(e) => setPet({ ...pet, Vaccinated: Number(e.target.value) })}
            >
              <option value={1}>Yes</option>
              <option value={2}>No</option>
              <option value={3}>Not sure</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-dewormed">Dewormed</label>
            <select
              id="pet-dewormed"
              value={pet.Dewormed}
              onChange={(e) => setPet({ ...pet, Dewormed: Number(e.target.value) })}
            >
              <option value={1}>Yes</option>
              <option value={2}>No</option>
              <option value={3}>Not sure</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-health">Health status</label>
            <select
              id="pet-health"
              value={pet.Health}
              onChange={(e) => setPet({ ...pet, Health: Number(e.target.value) })}
            >
              <option value={1}>Healthy</option>
              <option value={2}>Minor injury</option>
              <option value={3}>Serious injury</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="pet-fee">Adoption fee (RM)</label>
            <input
              id="pet-fee"
              type="number"
              min={0}
              max={1000}
              value={pet.Fee}
              onChange={(e) => setPet({ ...pet, Fee: Number(e.target.value) || 0 })}
            />
          </div>
          <div className="field">
            <label htmlFor="pet-photos">Uploaded photo count</label>
            <input
              id="pet-photos"
              type="number"
              min={0}
              max={20}
              value={pet.PhotoAmt}
              onChange={(e) => setPet({ ...pet, PhotoAmt: Number(e.target.value) || 0 })}
            />
          </div>
        </div>

        <div className="field">
          <label htmlFor="pet-desc">Rescue description</label>
          <textarea
            id="pet-desc"
            value={pet.Description}
            onChange={(e) => setPet({ ...pet, Description: e.target.value })}
          />
        </div>
      </section>

      <section className="panel stack" aria-label="Embedded widget preview">
        <div className="row-between">
          <span className="subsection-title">Drop-in footer widget preview</span>
          <span className="badge badge-pine">Simulated harness · Zero scraping</span>
        </div>

        <div className="panel-tint stack" style={{ gap: 10 }}>
          <div style={{ fontFamily: 'var(--font-serif)', fontSize: 22 }}>
            {pet.Type === 1 ? 'Mixed-Breed Dog' : 'Domestic Rescue Cat'} ({pet.Age} months)
          </div>
          <p className="muted small">{pet.Description || 'No description provided yet.'}</p>
          {widgetBar}
        </div>

        <div className="stack" style={{ gap: 8 }}>
          <div className="row-between">
            <span className="subsection-title">Embed snippet for PetFinder.my</span>
            <button
              type="button"
              className="btn btn-outline"
              onClick={() => {
                void navigator.clipboard?.writeText(embedSnippet);
                setCopied(true);
                setTimeout(() => setCopied(false), 1800);
              }}
            >
              {copied ? 'Copied' : 'Copy snippet'}
            </button>
          </div>
          <pre className="code-block">{embedSnippet}</pre>
          <p className="small muted">
            Note: AIPW uplift figures are observational estimates grouped by RescuerID; shelter
            capacity and baseline health can still confound non-randomized treatments.
          </p>
        </div>
      </section>
    </div>
  );
}
