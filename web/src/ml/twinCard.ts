import type { ShelterTwinRecord } from './types';
import { sanitizePetName } from './vision';

export interface TwinCardOptions {
  userImg: HTMLImageElement;
  twinImg?: HTMLImageElement | null;
  twin: ShelterTwinRecord;
  donorPetName: string;
  amountRm: number;
  milestoneLabel: string;
  receiptCode: string;
}

export interface RescuerPosterOptions {
  heroImg: HTMLImageElement;
  petName: string;
  species: 'Dog' | 'Cat';
  ageMonths: number;
  pawpularity: number;
  longStayRisk: number;
  milestoneLabel: string;
  milestoneRm: number;
  topTip: string;
}

function drawCoverImage(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  x: number,
  y: number,
  w: number,
  h: number,
  radius: number
): void {
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, radius);
  ctx.clip();
  const ratio = Math.max(w / img.naturalWidth, h / img.naturalHeight);
  const drawW = img.naturalWidth * ratio;
  const drawH = img.naturalHeight * ratio;
  ctx.drawImage(img, x + (w - drawW) / 2, y + (h - drawH) / 2, drawW, drawH);
  ctx.restore();

  ctx.strokeStyle = '#D8E5DF';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, radius);
  ctx.stroke();
}

export function renderTwinImpactCard(canvas: HTMLCanvasElement, opts: TwinCardOptions): void {
  const width = 1200;
  const height = 675;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const hasTwinImg = Boolean(opts.twinImg && opts.twinImg.naturalWidth > 0);
  const donorName = sanitizePetName(opts.donorPetName);
  const twinName = sanitizePetName(opts.twin.name);

  // Editorial warm-white canvas with deep pine band
  ctx.fillStyle = '#F7FAF8';
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = '#112A22';
  ctx.fillRect(0, 0, width, 112);

  // Header brand
  ctx.fillStyle = '#F7FAF8';
  ctx.font = '600 28px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('PawTwin AI', 56, 56);
  ctx.fillStyle = '#A8C5BC';
  ctx.font = '400 20px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('Contest entry for PetFinder.my AI Fur Good · simulated receipt', 56, 88);

  // Right receipt badge
  ctx.fillStyle = '#D98218';
  ctx.beginPath();
  ctx.roundRect(width - 280, 34, 224, 46, 8);
  ctx.fill();
  ctx.fillStyle = '#FFFFFF';
  ctx.font = '600 18px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(`DuitNow #${opts.receiptCode}`, width - 258, 63);

  let textX = 436;
  let textW = 708;

  if (hasTwinImg && opts.twinImg) {
    // Side-by-side donor + matched shelter twin portraits
    drawCoverImage(ctx, opts.userImg, 56, 152, 232, 232, 12);
    drawCoverImage(ctx, opts.twinImg, 312, 152, 232, 232, 12);

    // Connector pill between frames
    ctx.fillStyle = '#0F766E';
    ctx.beginPath();
    ctx.arc(300, 268, 18, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#F7FAF8';
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.fillStyle = '#FFFFFF';
    ctx.font = '700 20px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.fillText('+', 293.5, 275);

    ctx.fillStyle = '#4C635B';
    ctx.font = '600 15px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.fillText(`Your pet: ${donorName}`, 56, 412, 232);
    ctx.fillText(`Shelter twin: ${twinName}`, 312, 412, 232);

    ctx.fillStyle = '#6C817A';
    ctx.font = '400 13px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.fillText('Twin photo: PetFinder.my starter dataset', 312, 434, 232);

    textX = 584;
    textW = 560;
  } else {
    drawCoverImage(ctx, opts.userImg, 56, 152, 340, 340, 12);
  }

  // Headline + story
  ctx.fillStyle = '#0F766E';
  ctx.font = '600 19px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('Shelter Twin matched locally in browser', textX, 196, textW);

  ctx.fillStyle = '#112A22';
  ctx.font = hasTwinImg
    ? '500 42px "Newsreader", Georgia, serif'
    : '500 50px "Newsreader", Georgia, serif';
  ctx.fillText(`${donorName} funded ${twinName}`, textX, hasTwinImg ? 252 : 260, textW);

  ctx.fillStyle = '#4C635B';
  ctx.font = '400 24px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(`${opts.milestoneLabel} · RM ${opts.amountRm.toFixed(2)}`, textX, hasTwinImg ? 302 : 314, textW);

  // Impact stats strip
  const boxY = hasTwinImg ? 344 : 356;
  const boxH = hasTwinImg ? 132 : 136;
  ctx.fillStyle = '#FFFFFF';
  ctx.beginPath();
  ctx.roundRect(textX, boxY, textW, boxH, 12);
  ctx.fill();
  ctx.strokeStyle = '#D8E5DF';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  const riskPct = (opts.twin.long_stay_risk * 100).toFixed(0);
  const metrics = [
    { label: 'Twin long-stay risk', value: `${riskPct}%` },
    { label: 'Species & age', value: `${opts.twin.species}, ${opts.twin.age_months}m` },
    { label: 'Net (DuitNow)', value: '99.7%+' },
  ];
  const colStep = hasTwinImg ? 182 : 230;
  metrics.forEach((m, idx) => {
    const x = textX + 24 + idx * colStep;
    ctx.fillStyle = '#4C635B';
    ctx.font = '500 15px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.fillText(m.label, x, boxY + 46, colStep - 12);
    ctx.fillStyle = '#112A22';
    ctx.font = hasTwinImg
      ? '600 28px "Newsreader", Georgia, serif'
      : '600 32px "Newsreader", Georgia, serif';
    ctx.fillText(m.value, x, boxY + 92, colStep - 12);
  });

  // Footer
  ctx.strokeStyle = '#D8E5DF';
  ctx.beginPath();
  ctx.moveTo(56, 558);
  ctx.lineTo(width - 56, 558);
  ctx.stroke();

  ctx.fillStyle = '#4C635B';
  ctx.font = '400 19px "Plus Jakarta Sans", system-ui, sans-serif';
  const footerText = hasTwinImg
    ? 'Zero server GPU ($0.00 inference) · Photo credit: PetFinder.my starter dataset.'
    : 'Zero server GPU used ($0.00 inference). Share this card to help another overlooked rescue pet.';
  ctx.fillText(footerText, 56, 608, 860);
  ctx.fillStyle = '#0F766E';
  ctx.font = '600 18px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(`Pet ID: ${opts.twin.pet_id}`, width - 250, 608);
}

export function renderRescuerPosterCard(canvas: HTMLCanvasElement, opts: RescuerPosterOptions): void {
  const size = 1080;
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const cleanName = sanitizePetName(opts.petName);
  const riskPct = Math.round(opts.longStayRisk * 100);

  // Canvas background
  ctx.fillStyle = '#F7FAF8';
  ctx.fillRect(0, 0, size, size);

  // Top pine header band
  ctx.fillStyle = '#112A22';
  ctx.fillRect(0, 0, size, 108);

  ctx.fillStyle = '#F7FAF8';
  ctx.font = '600 30px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('PawTwin AI', 64, 52);
  ctx.fillStyle = '#A8C5BC';
  ctx.font = '400 19px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('Rescuer Adoption & Micro-Funding Poster', 64, 82);

  // Species pill on right
  ctx.fillStyle = '#0F766E';
  ctx.beginPath();
  ctx.roundRect(size - 244, 32, 180, 44, 22);
  ctx.fill();
  ctx.fillStyle = '#FFFFFF';
  ctx.font = '600 18px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(`${opts.species} · ${opts.ageMonths}m`, size - 210, 61, 130);

  // Ranked #1 Hero Photo frame
  drawCoverImage(ctx, opts.heroImg, 64, 140, 952, 530, 14);

  // #1 Hero badge overlay top-left of photo
  ctx.fillStyle = '#112A22';
  ctx.beginPath();
  ctx.roundRect(88, 164, 238, 42, 8);
  ctx.fill();
  ctx.fillStyle = '#FFFFFF';
  ctx.font = '600 17px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(`#1 Hero · Pawpularity ${opts.pawpularity.toFixed(1)}`, 104, 191, 210);

  // Pet headline
  ctx.fillStyle = '#112A22';
  ctx.font = '500 54px "Newsreader", Georgia, serif';
  ctx.fillText(`Help ${cleanName} find home faster`, 64, 738, 952);

  // Risk & Pawpularity pill strip
  ctx.fillStyle = riskPct >= 55 ? '#FBECEB' : '#FDF3E6';
  ctx.beginPath();
  ctx.roundRect(64, 764, 340, 44, 22);
  ctx.fill();
  ctx.fillStyle = riskPct >= 55 ? '#C2362B' : '#8A4F07';
  ctx.font = '600 19px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(`${riskPct}% estimated >100d wait risk`, 86, 793, 300);

  ctx.fillStyle = '#E6F4F2';
  ctx.beginPath();
  ctx.roundRect(420, 764, 304, 44, 22);
  ctx.fill();
  ctx.fillStyle = '#0F766E';
  ctx.font = '600 19px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(`Photo score: ${opts.pawpularity.toFixed(1)} / 100`, 444, 793, 260);

  // Milestone sponsorship card
  ctx.fillStyle = '#FFFFFF';
  ctx.beginPath();
  ctx.roundRect(64, 836, 952, 132, 14);
  ctx.fill();
  ctx.strokeStyle = '#D8E5DF';
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = '#4C635B';
  ctx.font = '500 18px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('Recommended care milestone (Model 1 + AIPW)', 96, 878);
  ctx.fillStyle = '#112A22';
  ctx.font = '600 32px "Newsreader", Georgia, serif';
  ctx.fillText(`${opts.milestoneLabel} · RM ${opts.milestoneRm.toFixed(2)}`, 96, 922, 620);
  ctx.fillStyle = '#4C635B';
  ctx.font = '400 17px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(opts.topTip, 96, 952, 640);

  // Amber CTA badge
  ctx.fillStyle = '#D98218';
  ctx.beginPath();
  ctx.roundRect(756, 868, 228, 68, 10);
  ctx.fill();
  ctx.fillStyle = '#FFFFFF';
  ctx.font = '700 20px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('DuitNow QR', 810, 898);
  ctx.font = '500 15px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('0% NGO fee · Simulated', 784, 922);

  // Footer
  ctx.strokeStyle = '#D8E5DF';
  ctx.beginPath();
  ctx.moveTo(64, 998);
  ctx.lineTo(size - 64, 998);
  ctx.stroke();

  ctx.fillStyle = '#4C635B';
  ctx.font = '400 18px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(
    'PawTwin AI · Contest entry for PetFinder.my AI Fur Good (simulated — not official service)',
    64,
    1036,
    780
  );
  ctx.fillStyle = '#0F766E';
  ctx.font = '600 17px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('0 server GPU', size - 180, 1036);
}

export function downloadCanvasPng(canvas: HTMLCanvasElement, filename: string): void {
  const link = document.createElement('a');
  link.download = filename;
  link.href = canvas.toDataURL('image/png');
  link.click();
}
