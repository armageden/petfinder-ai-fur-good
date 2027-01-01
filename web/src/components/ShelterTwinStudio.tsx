import { useEffect, useMemo, useRef, useState } from 'react';
import { extractAdoptionFeaturesForModel, predictAdoptionFromJson } from '../ml/lgbm';
import {
  downloadCanvasPng,
  renderRescuerPosterCard,
  renderTwinImpactCard,
} from '../ml/twinCard';
import {
  runVisionInference,
  sanitizePetName,
  type RankedShelterTwin,
  type VisionAnalysisResult,
} from '../ml/vision';
import type { AdoptionModelArtifact, ShelterTwinIndex } from '../ml/types';
import type { LinkedVisionFeatures } from './ListingWidgetSandbox';

interface ShelterTwinStudioProps {
  artBase: string;
  adoptionModel: AdoptionModelArtifact;
  twinIndex: ShelterTwinIndex;
  onnxUrl: string;
  normalization?: 'imagenet' | 'minus_one_one';
  onSendToWidget?: (vision: LinkedVisionFeatures) => void;
}

interface ScoredCampaignPhoto {
  id: string;
  label: string;
  url: string;
  img: HTMLImageElement;
  analysis: VisionAnalysisResult;
}

const PRESET_AMOUNTS = [
  { rm: 15, label: 'Deworming Care Pack' },
  { rm: 30, label: 'Vaccination Boost' },
  { rm: 60, label: 'Sterilization Sponsorship' },
];

function extractVisionLink(
  analysis: VisionAnalysisResult,
  photoAmt?: number,
  previewUrl?: string
): LinkedVisionFeatures {
  const byName = (name: string, fallback: number) =>
    analysis.traits.find((t) => t.name === name)?.probability ?? fallback;
  return {
    pawpularity: analysis.pawpularity,
    blurProb: byName('Blur', 0.05),
    eyesProb: byName('Eyes', 0.75),
    faceProb: byName('Face', 0.85),
    photoAmt,
    previewUrl,
  };
}

function loadImageElement(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not decode the selected image file.'));
    img.src = url;
  });
}

export function ShelterTwinStudio({
  artBase,
  adoptionModel,
  twinIndex,
  onnxUrl,
  normalization = 'minus_one_one',
  onSendToWidget,
}: ShelterTwinStudioProps) {
  const [mode, setMode] = useState<'donor' | 'rescuer'>('donor');

  // Donor mode state
  const fileInputRef = useRef<HTMLInputElement>(null);
  const cardCanvasRef = useRef<HTMLCanvasElement>(null);
  const [imgSrc, setImgSrc] = useState<string | null>(null);
  const [loadedImg, setLoadedImg] = useState<HTMLImageElement | null>(null);
  const [donorPetName, setDonorPetName] = useState('Milo');
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VisionAnalysisResult | null>(null);
  const [selectedTwin, setSelectedTwin] = useState<RankedShelterTwin | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [brokenThumbs, setBrokenThumbs] = useState<Record<string, boolean>>({});

  const [checkoutOpen, setCheckoutOpen] = useState(false);
  const [checkoutAmount, setCheckoutAmount] = useState(30);
  const [checkoutRail, setCheckoutRail] = useState<'duitnow' | 'stripe'>('duitnow');
  const [receiptCode, setReceiptCode] = useState<string | null>(null);

  // Rescuer mode state
  const multiInputRef = useRef<HTMLInputElement>(null);
  const posterCanvasRef = useRef<HTMLCanvasElement>(null);
  const [campaignPhotos, setCampaignPhotos] = useState<ScoredCampaignPhoto[]>([]);
  const [campaignBusy, setCampaignBusy] = useState(false);
  const [campaignError, setCampaignError] = useState<string | null>(null);
  const [posterName, setPosterName] = useState('Kopi');
  const [posterSpecies, setPosterSpecies] = useState<'Dog' | 'Cat'>('Dog');
  const [posterAgeMonths, setPosterAgeMonths] = useState(36);
  const [posterSterilized, setPosterSterilized] = useState(2);
  const [posterVaccinated, setPosterVaccinated] = useState(2);
  const [posterDewormed, setPosterDewormed] = useState(2);
  const [posterGenerated, setPosterGenerated] = useState(false);

  const base = import.meta.env.BASE_URL || './';
  const sampleUrl = (name: string) => `${base.endsWith('/') ? base : `${base}/`}samples/${name}`;

  const analyzeImageUrl = async (url: string, labelName?: string) => {
    setError(null);
    setReceiptCode(null);
    setImgSrc(url);
    if (labelName) setDonorPetName(labelName);
    setAnalyzing(true);
    try {
      const img = await loadImageElement(url);
      setLoadedImg(img);
      const analysis = await runVisionInference(img, twinIndex, onnxUrl, normalization);
      setResult(analysis);
      setSelectedTwin(analysis.topTwins[0] ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Vision inference failed.');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleFile = (file: File) => {
    if (!file.type.startsWith('image/')) {
      setError('Upload a JPG, PNG, or WebP image file.');
      return;
    }
    const objUrl = URL.createObjectURL(file);
    void analyzeImageUrl(objUrl);
  };

  const scoreCampaignBatch = async (items: Array<{ label: string; url: string }>) => {
    setCampaignError(null);
    setPosterGenerated(false);
    setCampaignBusy(true);
    try {
      const scored: ScoredCampaignPhoto[] = [];
      for (let i = 0; i < items.length; i += 1) {
        const img = await loadImageElement(items[i].url);
        const analysis = await runVisionInference(img, twinIndex, onnxUrl, normalization);
        scored.push({
          id: `${items[i].label}-${i}-${Date.now()}`,
          label: items[i].label,
          url: items[i].url,
          img,
          analysis,
        });
      }
      scored.sort((a, b) => {
        if (a.analysis.isPet !== b.analysis.isPet) return a.analysis.isPet ? -1 : 1;
        return b.analysis.pawpularity - a.analysis.pawpularity;
      });
      setCampaignPhotos(scored);
    } catch (err) {
      setCampaignError(err instanceof Error ? err.message : 'Batch photo ranking failed.');
    } finally {
      setCampaignBusy(false);
    }
  };

  const handleMultiFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const valid = Array.from(fileList)
      .filter((f) => f.type.startsWith('image/'))
      .slice(0, 5);
    if (valid.length === 0) {
      setCampaignError('Select 1 to 5 JPG, PNG, or WebP image files.');
      return;
    }
    const items = valid.map((f) => ({ label: f.name, url: URL.createObjectURL(f) }));
    void scoreCampaignBatch(items);
  };

  // Render side-by-side Twin Impact Card when checkout completes.
  useEffect(() => {
    if (!receiptCode || !loadedImg || !selectedTwin || !cardCanvasRef.current) return;
    let cancelled = false;
    const milestone =
      PRESET_AMOUNTS.find((m) => m.rm === checkoutAmount)?.label ??
      selectedTwin.pet.milestone_label;
    const thumbFile = selectedTwin.pet.thumb_file;
    const draw = (twinImg: HTMLImageElement | null) => {
      if (cancelled || !cardCanvasRef.current) return;
      renderTwinImpactCard(cardCanvasRef.current, {
        userImg: loadedImg,
        twinImg,
        twin: selectedTwin.pet,
        donorPetName: donorPetName.trim() || 'Your Pet',
        amountRm: checkoutAmount,
        milestoneLabel: milestone,
        receiptCode,
      });
    };
    if (thumbFile && !brokenThumbs[selectedTwin.pet.pet_id]) {
      loadImageElement(`${artBase}/${thumbFile}`)
        .then((tImg) => draw(tImg))
        .catch(() => draw(null));
    } else {
      draw(null);
    }
    return () => {
      cancelled = true;
    };
  }, [receiptCode, loadedImg, selectedTwin, checkoutAmount, donorPetName, artBase, brokenThumbs]);

  const confirmSimulatedCheckout = () => {
    const code = Math.random().toString(36).slice(2, 8).toUpperCase();
    setReceiptCode(code);
    setCheckoutOpen(false);
  };

  const validCampaignPhotos = useMemo(
    () => campaignPhotos.filter((p) => p.analysis.isPet),
    [campaignPhotos]
  );
  const heroPhoto = validCampaignPhotos[0] ?? null;

  const heroMilestone = useMemo(() => {
    if (posterSterilized !== 1) return { label: 'Sterilization Sponsorship', rm: 60 };
    if (posterVaccinated !== 1) return { label: 'Vaccination Boost', rm: 30 };
    if (posterDewormed !== 1) return { label: 'Deworming Care Pack', rm: 15 };
    return { label: 'Nutrition & Vet Care Pack', rm: 20 };
  }, [posterSterilized, posterVaccinated, posterDewormed]);

  const heroRisk = useMemo(() => {
    if (!heroPhoto) return null;
    const link = extractVisionLink(heroPhoto.analysis, validCampaignPhotos.length, heroPhoto.url);
    const feats = extractAdoptionFeaturesForModel(
      {
        Type: posterSpecies === 'Dog' ? 1 : 2,
        Age: posterAgeMonths,
        Breed1: 307,
        Breed2: 0,
        Gender: 2,
        Color1: 2,
        MaturitySize: 2,
        FurLength: 1,
        Vaccinated: posterVaccinated,
        Dewormed: posterDewormed,
        Sterilized: posterSterilized,
        Health: 1,
        Quantity: 1,
        Fee: 0,
        PhotoAmt: validCampaignPhotos.length,
        VideoAmt: 0,
        Description: 'Rescue pet looking for a gentle home and care sponsorship.',
        vision_pawpularity: link.pawpularity,
        vision_blur_prob: link.blurProb,
        vision_eyes_prob: link.eyesProb,
        vision_face_prob: link.faceProb,
      },
      adoptionModel
    );
    return predictAdoptionFromJson(adoptionModel, feats).calibratedProb;
  }, [
    heroPhoto,
    validCampaignPhotos.length,
    posterSpecies,
    posterAgeMonths,
    posterSterilized,
    posterVaccinated,
    posterDewormed,
    adoptionModel,
  ]);

  const heroTopTip = useMemo(() => {
    if (!heroPhoto) return '';
    const lowest = [...heroPhoto.analysis.traits].sort((a, b) => a.probability - b.probability)[0];
    return lowest ? `${lowest.name}: ${lowest.tip}` : 'Clear, well-lit portrait ready to publish.';
  }, [heroPhoto]);

  useEffect(() => {
    if (!posterGenerated || !heroPhoto || !posterCanvasRef.current || heroRisk === null) return;
    renderRescuerPosterCard(posterCanvasRef.current, {
      heroImg: heroPhoto.img,
      petName: posterName.trim() || 'Shelter Rescue',
      species: posterSpecies,
      ageMonths: posterAgeMonths,
      pawpularity: heroPhoto.analysis.pawpularity,
      longStayRisk: heroRisk,
      milestoneLabel: heroMilestone.label,
      milestoneRm: heroMilestone.rm,
      topTip: heroTopTip,
    });
  }, [
    posterGenerated,
    heroPhoto,
    heroRisk,
    posterName,
    posterSpecies,
    posterAgeMonths,
    heroMilestone,
    heroTopTip,
  ]);

  const lowestTraits = result
    ? [...result.traits].sort((a, b) => a.probability - b.probability).slice(0, 2)
    : [];

  return (
    <div className="stack">
      <div className="mode-switch" role="tablist" aria-label="Studio mode">
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'donor'}
          className={`mode-btn${mode === 'donor' ? ' active' : ''}`}
          onClick={() => setMode('donor')}
        >
          Donor Mode — Match a Shelter Twin
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'rescuer'}
          className={`mode-btn${mode === 'rescuer' ? ' active' : ''}`}
          onClick={() => setMode('rescuer')}
        >
          Rescuer Mode — Multi-Photo Campaign Optimizer
        </button>
      </div>

      {mode === 'donor' ? (
        <>
          <div className="grid-2">
            <section className="panel stack" aria-label="Upload pet photo">
              <div>
                <h2 className="section-title">Rescue Twin Studio</h2>
                <p className="muted" style={{ marginTop: 6 }}>
                  Upload a pet photo to score photo quality, detect non-pet uploads, and match an
                  overlooked shelter twin right inside this browser tab.
                </p>
              </div>

              <div
                className={`dropzone${dragOver ? ' dragover' : ''}`}
                role="button"
                tabIndex={0}
                onClick={() => fileInputRef.current?.click()}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
                }}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  const f = e.dataTransfer.files[0];
                  if (f) handleFile(f);
                }}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleFile(f);
                  }}
                />
                <p style={{ fontWeight: 600 }}>Drop a photo here or click to choose a file</p>
                <p className="muted small" style={{ marginTop: 4 }}>
                  Runs locally via ONNX Runtime Web (WASM). Photos never leave your device.
                </p>
              </div>

              <div className="row">
                <span className="small muted">One-click judge samples:</span>
                <button
                  type="button"
                  className="btn btn-outline"
                  disabled={analyzing}
                  onClick={() => void analyzeImageUrl(sampleUrl('sample_dog.jpg'), 'Kopi')}
                >
                  Test Dog
                </button>
                <button
                  type="button"
                  className="btn btn-outline"
                  disabled={analyzing}
                  onClick={() => void analyzeImageUrl(sampleUrl('sample_cat.jpg'), 'Teh')}
                >
                  Test Cat
                </button>
                <button
                  type="button"
                  className="btn btn-outline"
                  disabled={analyzing}
                  onClick={() =>
                    void analyzeImageUrl(sampleUrl('sample_nonpet_ood.jpg'), 'Checkerboard')
                  }
                >
                  Non-Pet OOD Test
                </button>
              </div>

              <div className="field">
                <label htmlFor="donor-pet-name">Your pet name (used on the Twin Impact Card)</label>
                <input
                  id="donor-pet-name"
                  type="text"
                  value={donorPetName}
                  maxLength={24}
                  onChange={(e) => setDonorPetName(e.target.value)}
                />
              </div>

              {imgSrc && (
                <img
                  className="preview-img"
                  src={imgSrc}
                  alt="Uploaded pet preview for local ONNX analysis"
                />
              )}

              {error && <div className="alert alert-crimson">{error}</div>}
              {analyzing && (
                <div className="alert alert-pine">
                  Running quantized browser ONNX inference (0 ms server / $0.00 GPU)...
                </div>
              )}
            </section>

            <section className="panel stack" aria-label="Inference results">
              {!result && !analyzing && (
                <div className="panel-tint stack">
                  <h3 className="subsection-title">Ready for local inference</h3>
                  <p className="muted">
                    Choose a photo or click <strong>Test Dog</strong> to load the static opset-17
                    ONNX vision network and search {twinIndex.count} quantized shelter embeddings
                    locally.
                  </p>
                </div>
              )}

              {result && (
                <>
                  <div className="row-between">
                    <span className="subsection-title">Local ONNX readout</span>
                    <span className="badge badge-pine">
                      {result.inferenceMs.toFixed(0)} ms inference
                      {result.loadMs >= 50 ? ` (+${(result.loadMs / 1000).toFixed(1)}s cold load)` : ''}{' '}
                      · $0.00 GPU
                    </span>
                  </div>

                  <div className="stat-strip">
                    <div className="stat-box">
                      <div className="stat-label">Pawpularity score</div>
                      <div className="stat-value">{result.pawpularity.toFixed(1)}</div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Pet confidence</div>
                      <div className="stat-value">
                        {(result.petInDistProb * 100).toFixed(0)}%
                      </div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Closest catalog dHash</div>
                      <div className="stat-value">{result.minCatalogHamming} bits</div>
                    </div>
                  </div>

                  {!result.isPet ? (
                    <div className="alert alert-crimson stack" style={{ gap: 6 }}>
                      <strong>Out-of-distribution upload blocked from matching</strong>
                      <span>{result.oodReason}</span>
                      <span className="small">
                        Fix: upload a natural photograph showing a dog or cat face clearly lit.
                      </span>
                    </div>
                  ) : (
                    <>
                      <div className="stack" style={{ gap: 8 }}>
                        <div className="subsection-title">
                          Photo composition diagnostics (12 flags)
                        </div>
                        {result.traits.map((t) => (
                          <div className="bar-row" key={t.name}>
                            <span>{t.name}</span>
                            <div className="bar-track">
                              <div
                                className={`bar-fill${t.probability < 0.35 ? ' amber' : ''}`}
                                style={{ width: `${Math.round(t.probability * 100)}%` }}
                              />
                            </div>
                            <span className="small muted">{Math.round(t.probability * 100)}%</span>
                          </div>
                        ))}
                      </div>

                      {lowestTraits.length > 0 && (
                        <div className="panel-tint stack" style={{ gap: 6 }}>
                          <div className="subsection-title">Highest-leverage photo fixes</div>
                          {lowestTraits.map((tr) => (
                            <p key={tr.name} className="small muted">
                              <strong>{tr.name}:</strong> {tr.tip}
                            </p>
                          ))}
                        </div>
                      )}

                      <div className="stack" style={{ gap: 10 }}>
                        <div className="subsection-title">
                          Top 3 urgency-weighted Shelter Twins (65% visual + 35% wait risk)
                        </div>
                        {result.topTwins.map((item) => {
                          const isSel = selectedTwin?.pet.pet_id === item.pet.pet_id;
                          const displayName = sanitizePetName(item.pet.name);
                          const hasThumb =
                            Boolean(item.pet.thumb_file) && !brokenThumbs[item.pet.pet_id];
                          return (
                            <div
                              key={item.pet.pet_id}
                              className={`twin-card${isSel ? ' selected' : ''}`}
                            >
                              <div className="twin-row">
                                {hasThumb ? (
                                  <div className="twin-thumb-wrap">
                                    <img
                                      className="twin-thumb"
                                      src={`${artBase}/${item.pet.thumb_file}`}
                                      alt={`${displayName} shelter twin`}
                                      onError={() =>
                                        setBrokenThumbs((prev) => ({
                                          ...prev,
                                          [item.pet.pet_id]: true,
                                        }))
                                      }
                                    />
                                    <span className="photo-credit">PetFinder.my</span>
                                  </div>
                                ) : (
                                  <div className="twin-avatar" aria-hidden="true">
                                    {item.pet.species.toUpperCase()}
                                  </div>
                                )}
                                <div className="stack" style={{ gap: 6, flex: 1, minWidth: 0 }}>
                                  <div className="row-between">
                                    <div>
                                      <strong
                                        style={{ fontFamily: 'var(--font-serif)', fontSize: 19 }}
                                      >
                                        {displayName}
                                      </strong>{' '}
                                      <span className="muted small">
                                        {item.pet.species}, {item.pet.age_months}m ·{' '}
                                        {item.pet.pet_id}
                                      </span>
                                    </div>
                                    <span className="badge badge-crimson">
                                      {(item.pet.long_stay_risk * 100).toFixed(0)}% &gt;100d risk
                                    </span>
                                  </div>
                                  <div className="row-between small muted">
                                    <span>
                                      Cosine {(item.cosine * 100).toFixed(1)}% · Next care:{' '}
                                      {item.pet.milestone_label} (RM {item.pet.milestone_rm})
                                    </span>
                                    <button
                                      type="button"
                                      className={`btn ${isSel ? 'btn-pine' : 'btn-outline'}`}
                                      onClick={() => {
                                        setSelectedTwin(item);
                                        setCheckoutAmount(item.pet.milestone_rm);
                                      }}
                                    >
                                      {isSel ? 'Selected' : 'Select twin'}
                                    </button>
                                  </div>
                                </div>
                              </div>
                            </div>
                          );
                        })}

                        {selectedTwin && (
                          <div className="row-between panel-tint">
                            <div>
                              <strong>Sponsor {sanitizePetName(selectedTwin.pet.name)}</strong>
                              <p className="small muted">
                                Simulated micro-sponsorship unlocks a shareable Twin Impact Card.
                              </p>
                            </div>
                            <button
                              type="button"
                              className="btn btn-amber"
                              onClick={() => {
                                setCheckoutAmount(selectedTwin.pet.milestone_rm);
                                setCheckoutOpen(true);
                              }}
                            >
                              Sponsor RM {selectedTwin.pet.milestone_rm}
                            </button>
                          </div>
                        )}
                      </div>
                    </>
                  )}
                </>
              )}
            </section>
          </div>

          {receiptCode && selectedTwin && (
            <section className="panel stack" aria-label="Twin Impact Card">
              <div className="row-between">
                <div>
                  <h3 className="section-title">Twin Impact Card generated</h3>
                  <p className="muted small">
                    Simulated DuitNow receipt #{receiptCode} (no real money charged).
                  </p>
                </div>
                <button
                  type="button"
                  className="btn btn-pine"
                  onClick={() => {
                    if (cardCanvasRef.current) {
                      downloadCanvasPng(
                        cardCanvasRef.current,
                        `pawtwin-impact-${selectedTwin.pet.pet_id}.png`
                      );
                    }
                  }}
                >
                  Download PNG
                </button>
              </div>
              <canvas ref={cardCanvasRef} className="twin-canvas" />
            </section>
          )}
        </>
      ) : (
        <div className="stack">
          <section className="panel stack" aria-label="Multi-photo rescuer campaign optimizer">
            <div className="row-between">
              <div>
                <h2 className="section-title">Multi-Photo Rescuer Campaign Optimizer</h2>
                <p className="muted" style={{ marginTop: 4 }}>
                  Upload 1–5 rescue photos to rank the highest-Pawpularity hero image, reject
                  non-pet flyers automatically, fuse visual quality into Model 1, and export a
                  1080×1080 adoption poster.
                </p>
              </div>
              <span className="badge badge-pine">100% browser WASM</span>
            </div>

            <div className="row">
              <input
                ref={multiInputRef}
                type="file"
                accept="image/*"
                multiple
                hidden
                onChange={(e) => handleMultiFiles(e.target.files)}
              />
              <button
                type="button"
                className="btn btn-pine"
                disabled={campaignBusy}
                onClick={() => multiInputRef.current?.click()}
              >
                Upload 1–5 Rescue Photos
              </button>
              <button
                type="button"
                className="btn btn-outline"
                disabled={campaignBusy}
                onClick={() =>
                  void scoreCampaignBatch([
                    { label: 'Candidate A (Dog)', url: sampleUrl('sample_dog.jpg') },
                    { label: 'Candidate B (Cat)', url: sampleUrl('sample_cat.jpg') },
                    { label: 'Candidate C (Flyer/OOD)', url: sampleUrl('sample_nonpet_ood.jpg') },
                  ])
                }
              >
                Try 3-Photo Rescuer Demo
              </button>
            </div>

            {campaignError && <div className="alert alert-crimson">{campaignError}</div>}
            {campaignBusy && (
              <div className="alert alert-pine">
                Scoring all candidate photos locally via ONNX Runtime Web...
              </div>
            )}

            {campaignPhotos.length > 0 && (
              <div className="photo-rank-grid">
                {campaignPhotos.map((p, idx) => {
                  const isHero = heroPhoto?.id === p.id;
                  const eyes = Math.round(
                    (p.analysis.traits.find((t) => t.name === 'Eyes')?.probability ?? 0) * 100
                  );
                  const face = Math.round(
                    (p.analysis.traits.find((t) => t.name === 'Face')?.probability ?? 0) * 100
                  );
                  const blur = Math.round(
                    (p.analysis.traits.find((t) => t.name === 'Blur')?.probability ?? 0) * 100
                  );
                  return (
                    <div
                      key={p.id}
                      className={`photo-rank-card${isHero ? ' hero' : !p.analysis.isPet ? ' ood' : ''}`}
                    >
                      <img className="photo-rank-img" src={p.url} alt={p.label} />
                      <div className="row-between">
                        <strong className="small">{p.label}</strong>
                        {isHero ? (
                          <span className="badge badge-pine">#1 Hero</span>
                        ) : !p.analysis.isPet ? (
                          <span className="badge badge-crimson">OOD Blocked</span>
                        ) : (
                          <span className="badge badge-amber">Rank #{idx + 1}</span>
                        )}
                      </div>
                      {p.analysis.isPet ? (
                        <div className="small muted">
                          <div>
                            Pawpularity: <strong>{p.analysis.pawpularity.toFixed(1)}</strong>
                          </div>
                          <div>
                            Eyes {eyes}% · Face {face}% · Blur {blur}%
                          </div>
                        </div>
                      ) : (
                        <p className="small" style={{ color: '#7d1f18' }}>
                          {p.analysis.oodReason ?? 'Non-pet image rejected.'}
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {heroPhoto && heroRisk !== null && (
            <section className="panel stack" aria-label="Hero photo actions and poster">
              <div className="row-between">
                <div>
                  <h3 className="subsection-title">
                    #1 Hero Photo: {heroPhoto.label} (Pawpularity{' '}
                    {heroPhoto.analysis.pawpularity.toFixed(1)})
                  </h3>
                  <p className="small muted">{heroTopTip}</p>
                </div>
                <span className="badge badge-amber">
                  {(heroRisk * 100).toFixed(1)}% Model 1 &gt;100d risk
                </span>
              </div>

              <div className="field-grid">
                <div className="field">
                  <label htmlFor="poster-name">Rescue pet name</label>
                  <input
                    id="poster-name"
                    type="text"
                    value={posterName}
                    maxLength={24}
                    onChange={(e) => setPosterName(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="poster-species">Species</label>
                  <select
                    id="poster-species"
                    value={posterSpecies}
                    onChange={(e) => setPosterSpecies(e.target.value as 'Dog' | 'Cat')}
                  >
                    <option value="Dog">Dog</option>
                    <option value="Cat">Cat</option>
                  </select>
                </div>
                <div className="field">
                  <label htmlFor="poster-age">Age (months)</label>
                  <input
                    id="poster-age"
                    type="number"
                    min={1}
                    max={240}
                    value={posterAgeMonths}
                    onChange={(e) => setPosterAgeMonths(Number(e.target.value) || 1)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="poster-sterilized">Sterilized</label>
                  <select
                    id="poster-sterilized"
                    value={posterSterilized}
                    onChange={(e) => setPosterSterilized(Number(e.target.value))}
                  >
                    <option value={1}>Yes</option>
                    <option value={2}>No</option>
                    <option value={3}>Not sure</option>
                  </select>
                </div>
                <div className="field">
                  <label htmlFor="poster-vaccinated">Vaccinated</label>
                  <select
                    id="poster-vaccinated"
                    value={posterVaccinated}
                    onChange={(e) => setPosterVaccinated(Number(e.target.value))}
                  >
                    <option value={1}>Yes</option>
                    <option value={2}>No</option>
                    <option value={3}>Not sure</option>
                  </select>
                </div>
                <div className="field">
                  <label htmlFor="poster-dewormed">Dewormed</label>
                  <select
                    id="poster-dewormed"
                    value={posterDewormed}
                    onChange={(e) => setPosterDewormed(Number(e.target.value))}
                  >
                    <option value={1}>Yes</option>
                    <option value={2}>No</option>
                    <option value={3}>Not sure</option>
                  </select>
                </div>
              </div>
              <p className="small muted">
                Recommended poster milestone:{' '}
                <strong>
                  {heroMilestone.label} · RM {heroMilestone.rm}
                </strong>
              </p>

              <div className="row">
                {onSendToWidget && (
                  <button
                    type="button"
                    className="btn btn-pine"
                    onClick={() =>
                      onSendToWidget(
                        extractVisionLink(
                          heroPhoto.analysis,
                          validCampaignPhotos.length,
                          heroPhoto.url
                        )
                      )
                    }
                  >
                    Fuse into Model 1 Listing Widget
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-amber"
                  onClick={() => setPosterGenerated(true)}
                >
                  Generate 1080×1080 Adoption Poster PNG
                </button>
                {posterGenerated && (
                  <button
                    type="button"
                    className="btn btn-outline"
                    onClick={() => {
                      if (posterCanvasRef.current) {
                        downloadCanvasPng(posterCanvasRef.current, 'pawtwin-poster.png');
                      }
                    }}
                  >
                    Download Poster PNG
                  </button>
                )}
              </div>

              {posterGenerated && (
                <canvas
                  ref={posterCanvasRef}
                  className="poster-canvas"
                  aria-label="Generated 1080x1080 adoption poster preview"
                />
              )}
            </section>
          )}
        </div>
      )}

      {checkoutOpen && selectedTwin && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Simulated checkout"
        >
          <div className="modal-card">
            <div className="row-between">
              <h3 className="section-title">Sponsor {sanitizePetName(selectedTwin.pet.name)}</h3>
              <button
                type="button"
                className="btn btn-outline"
                onClick={() => setCheckoutOpen(false)}
              >
                Close
              </button>
            </div>
            <div className="alert alert-amber small">
              Simulated checkout only. No card data or live payment is processed.
            </div>
            <div className="row">
              {PRESET_AMOUNTS.map((m) => (
                <button
                  key={m.rm}
                  type="button"
                  className={`btn ${checkoutAmount === m.rm ? 'btn-amber' : 'btn-outline'}`}
                  onClick={() => setCheckoutAmount(m.rm)}
                >
                  RM {m.rm}
                </button>
              ))}
            </div>
            <div className="row">
              <button
                type="button"
                className={`btn ${checkoutRail === 'duitnow' ? 'btn-pine' : 'btn-outline'}`}
                onClick={() => setCheckoutRail('duitnow')}
              >
                DuitNow QR (0.0% NGO fee)
              </button>
              <button
                type="button"
                className={`btn ${checkoutRail === 'stripe' ? 'btn-pine' : 'btn-outline'}`}
                onClick={() => setCheckoutRail('stripe')}
              >
                Stripe MY (3% + RM 1)
              </button>
            </div>
            <p className="small muted">
              Net to shelter:{' '}
              <strong>
                RM{' '}
                {(checkoutRail === 'duitnow'
                  ? checkoutAmount
                  : Math.max(0, checkoutAmount * 0.97 - 1)
                ).toFixed(2)}
              </strong>{' '}
              out of RM {checkoutAmount.toFixed(2)}
            </p>
            <button type="button" className="btn btn-amber" onClick={confirmSimulatedCheckout}>
              Complete simulated sponsorship
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
