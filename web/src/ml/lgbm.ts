import type {
  AdoptionInput,
  AdoptionModelArtifact,
  FraudModelArtifact,
  LgbmTreeInfo,
  LgbmTreeNode,
} from './types';

function finiteOr(value: unknown, fallback: number): number {
  const num = Number(value);
  return Number.isFinite(num) ? num : fallback;
}

const URGENT_RE = /\b(?:urgent|emergency|critical|help|save)\b/i;
const MEDICAL_RE = /\b(?:vet|medical|injur|sick|clinic|surgery|vaccine)\b/i;
const FRIENDLY_RE = /\b(?:friendly|sweet|playful|gentle|loving|calm)\b/i;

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
  if (xs.length === 0 || ys.length === 0) {
    return x;
  }
  if (x <= xs[0]) {
    return ys[0];
  }
  const last = xs.length - 1;
  if (x >= xs[last]) {
    return ys[last];
  }
  let lo = 0;
  let hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const span = xs[hi] - xs[lo];
  if (span <= 0) {
    return ys[lo];
  }
  const t = (x - xs[lo]) / span;
  return ys[lo] + t * (ys[hi] - ys[lo]);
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
