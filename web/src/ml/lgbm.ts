import type {
  AdoptionInput,
  AdoptionModelArtifact,
  FraudModelArtifact,
  LgbmTreeInfo,
  LgbmTreeNode,
  TfidfModelSpec,
} from './types';

function finiteOr(value: unknown, fallback: number): number {
  const num = Number(value);
  return Number.isFinite(num) ? num : fallback;
}

const URGENT_RE = /\b(?:urgent|emergency|critical|help|save)\b/i;
const MEDICAL_RE = /\b(?:vet|medical|injur|sick|clinic|surgery|vaccine)\b/i;
const FRIENDLY_RE = /\b(?:friendly|sweet|playful|gentle|loving|calm)\b/i;
const SPAY_RE = /\b(?:spay|neuter|steriliz|fixed)\b/i;
const CONTACT_RE = /\b(?:whatsapp|call|sms|pm|dm|contact|01\d)\b/i;
const TOKEN_RE = /\b[a-z]{2,}\b/g;

export function scoreTfidfText(text: string, tfidfModel?: TfidfModelSpec): number {
  if (!tfidfModel) return 0.0;
  const tokens = (text ?? '').toLowerCase().match(TOKEN_RE);
  if (!tokens || tokens.length === 0) return tfidfModel.bias;

  const counts = new Map<number, number>();
  for (let i = 0; i < tokens.length; i += 1) {
    const idx = tfidfModel.vocab[tokens[i]];
    if (idx !== undefined) {
      counts.set(idx, (counts.get(idx) ?? 0) + 1);
    }
    if (i < tokens.length - 1) {
      const bgIdx = tfidfModel.vocab[`${tokens[i]} ${tokens[i + 1]}`];
      if (bgIdx !== undefined) {
        counts.set(bgIdx, (counts.get(bgIdx) ?? 0) + 1);
      }
    }
  }
  if (counts.size === 0) return tfidfModel.bias;

  let sqSum = 0.0;
  const entries: Array<[number, number]> = [];
  for (const [idx, tf] of counts.entries()) {
    const val = (1.0 + Math.log(tf)) * tfidfModel.idf[idx];
    entries.push([idx, val]);
    sqSum += val * val;
  }
  const norm = Math.sqrt(sqSum);
  if (norm <= 0.0) return tfidfModel.bias;

  let dot = tfidfModel.bias;
  for (let i = 0; i < entries.length; i += 1) {
    const [idx, val] = entries[i];
    dot += (val / norm) * tfidfModel.weights[idx];
  }
  return dot;
}

export function extractAdoptionFeatures(pet: AdoptionInput): number[] {
  const desc = (pet.Description ?? '').toString();
  const age = Math.max(0, finiteOr(pet.Age, 0));
  const breed1 = finiteOr(pet.Breed1, 0);
  const breed2 = finiteOr(pet.Breed2, 0);
  const fee = Math.max(0, finiteOr(pet.Fee, 0));
  const photoAmt = Math.max(0, finiteOr(pet.PhotoAmt, 0));
  const videoAmt = Math.max(0, finiteOr(pet.VideoAmt, 0));

  const vaccinated = finiteOr(pet.Vaccinated, 3);
  const dewormed = finiteOr(pet.Dewormed, 3);
  const sterilized = finiteOr(pet.Sterilized, 3);
  const health = finiteOr(pet.Health, 1);
  const trimmed = desc.trim();
  const wordCount = trimmed.length === 0 ? 0 : trimmed.split(/\s+/).length;

  return [
    finiteOr(pet.Type, 1) === 2 ? 1.0 : 0.0,
    age,
    Math.log1p(age),
    breed2 > 0 || breed1 === 307 ? 1.0 : 0.0,
    finiteOr(pet.Gender, 3),
    finiteOr(pet.MaturitySize, 2),
    finiteOr(pet.FurLength, 1),
    vaccinated === 1 ? 1.0 : 0.0,
    vaccinated === 3 ? 1.0 : 0.0,
    dewormed === 1 ? 1.0 : 0.0,
    sterilized === 1 ? 1.0 : 0.0,
    health > 1 ? 1.0 : 0.0,
    Math.max(1, finiteOr(pet.Quantity, 1)),
    Math.log1p(fee),
    fee === 0 ? 1.0 : 0.0,
    photoAmt,
    photoAmt > 0 ? 1.0 : 0.0,
    videoAmt,
    desc.length,
    wordCount,
    URGENT_RE.test(desc) ? 1.0 : 0.0,
    MEDICAL_RE.test(desc) ? 1.0 : 0.0,
    FRIENDLY_RE.test(desc) ? 1.0 : 0.0,
  ];
}

export function extractAdoptionFeaturesForModel(
  pet: AdoptionInput,
  model: Pick<AdoptionModelArtifact, 'feature_names' | 'tfidf_model'>
): number[] {
  const base23 = extractAdoptionFeatures(pet);
  if (model.feature_names.length === 23) {
    return base23;
  }
  const desc = (pet.Description ?? '').toString();
  const age = Math.max(0, finiteOr(pet.Age, 0));
  const breed1 = finiteOr(pet.Breed1, 0);
  const color1 = finiteOr(pet.Color1, 0);
  const qty = Math.max(1, finiteOr(pet.Quantity, 1));
  const photoAmt = Math.max(0, finiteOr(pet.PhotoAmt, 0));

  let alpha = 0;
  let upper = 0;
  let exclam = 0;
  for (let i = 0; i < desc.length; i += 1) {
    const c = desc.charCodeAt(i);
    if (c >= 65 && c <= 90) {
      alpha += 1;
      upper += 1;
    } else if (c >= 97 && c <= 122) {
      alpha += 1;
    } else if (c === 33) {
      exclam += 1;
    }
  }

  return [
    ...base23,
    color1 === 1 ? 1.0 : 0.0,
    color1 === 1 || color1 === 2 ? 1.0 : 0.0,
    breed1 === 307 || breed1 === 266 ? 1.0 : 0.0,
    age <= 4 ? 1.0 : 0.0,
    age >= 48 ? 1.0 : 0.0,
    photoAmt / qty,
    alpha > 0 ? upper / alpha : 0.0,
    exclam,
    SPAY_RE.test(desc) ? 1.0 : 0.0,
    CONTACT_RE.test(desc) ? 1.0 : 0.0,
    scoreTfidfText(desc, model.tfidf_model),
    finiteOr(pet.vision_pawpularity, 38.0),
    finiteOr(pet.vision_blur_prob, 0.05),
    finiteOr(pet.vision_eyes_prob, 0.75),
    finiteOr(pet.vision_face_prob, 0.85),
  ];
}

function evalTree(root: LgbmTreeNode, row: number[]): number {
  let node: LgbmTreeNode = root;
  while (node.leaf_value === undefined) {
    const featIdx = Number(node.split_feature);
    const val = row[featIdx];
    let goLeft: boolean;
    if (Number.isNaN(val)) {
      goLeft = Boolean(node.default_left ?? true);
    } else {
      const thresh = Number(node.threshold);
      const decision = node.decision_type ?? '<=';
      goLeft = decision === '==' ? val === thresh : val <= thresh;
    }
    const next = goLeft ? node.left_child : node.right_child;
    if (!next) {
      return 0.0;
    }
    node = next;
  }
  return Number(node.leaf_value);
}

export function evaluateLgbmTrees(trees: LgbmTreeInfo[], row: number[]): number {
  let margin = 0.0;
  for (let i = 0; i < trees.length; i += 1) {
    margin += evalTree(trees[i].tree_structure, row);
  }
  const clipped = Math.max(-50.0, Math.min(50.0, margin));
  return 1.0 / (1.0 + Math.exp(-clipped));
}

function interp1dClipped(x: number, xs: number[], ys: number[]): number {
  if (xs.length === 0 || ys.length === 0) return x;
  if (x <= xs[0]) return ys[0];
  const last = xs.length - 1;
  if (x >= xs[last]) return ys[last];
  let lo = 0;
  let hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const span = xs[hi] - xs[lo];
  if (span <= 0) return ys[lo];
  return ys[lo] + ((x - xs[lo]) / span) * (ys[hi] - ys[lo]);
}

export function predictAdoptionFromJson(
  model: Pick<AdoptionModelArtifact, 'trees' | 'calibrator'>,
  featureRow: number[]
): { rawProb: number; calibratedProb: number } {
  const rawProb = evaluateLgbmTrees(model.trees, featureRow);
  const calibratedProb = interp1dClipped(
    rawProb,
    model.calibrator.x_thresholds,
    model.calibrator.y_thresholds
  );
  return { rawProb, calibratedProb };
}

export function predictFraudFromJson(
  model: Pick<FraudModelArtifact, 'trees'>,
  featureRow: number[]
): number {
  return evaluateLgbmTrees(model.trees, featureRow);
}

function clampInt(raw: string | null, fallback: number, min: number, max: number): number {
  if (raw === null || raw.trim() === '') return fallback;
  const n = Math.round(Number(raw));
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export function parseEmbedPetParams(
  search: string,
  fallback: AdoptionInput
): { pet: AdoptionInput; petName: string | null } {
  const params = new URLSearchParams(search);
  const rawType = (params.get('type') ?? '').trim().toLowerCase();
  const typeVal =
    rawType === 'cat' || rawType === '2'
      ? 2
      : rawType === 'dog' || rawType === '1'
        ? 1
        : fallback.Type;

  const rawDesc = params.get('desc');
  const rawName = params.get('name');
  const petName =
    rawName && rawName.trim().length > 0 ? rawName.trim().slice(0, 32) : null;

  return {
    pet: {
      ...fallback,
      Type: typeVal,
      Age: clampInt(params.get('age'), fallback.Age, 0, 240),
      Color1: clampInt(params.get('color'), fallback.Color1 ?? 2, 1, 7),
      Sterilized: clampInt(params.get('sterilized'), fallback.Sterilized, 1, 3),
      Vaccinated: clampInt(params.get('vaccinated'), fallback.Vaccinated, 1, 3),
      Dewormed: clampInt(params.get('dewormed'), fallback.Dewormed, 1, 3),
      Health: clampInt(params.get('health'), fallback.Health, 1, 3),
      Fee: clampInt(params.get('fee'), fallback.Fee, 0, 5000),
      PhotoAmt: clampInt(params.get('photos'), fallback.PhotoAmt, 0, 30),
      Description:
        rawDesc !== null ? rawDesc.slice(0, 500) : fallback.Description,
    },
    petName,
  };
}
