import type { ShelterTwinRecord } from './types';
import { sanitizePetName } from './vision';

export interface TwinCardOptions {
  userImg: HTMLImageElement;
  twin: ShelterTwinRecord;
  donorPetName: string;
  amountRm: number;
  milestoneLabel: string;
  receiptCode: string;
}

export function renderTwinImpactCard(canvas: HTMLCanvasElement, opts: TwinCardOptions): void {
  const width = 1200;
  const height = 675;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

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

  // Donor pet portrait frame
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(56, 152, 340, 340, 12);
  ctx.clip();
  const ratio = Math.max(340 / opts.userImg.naturalWidth, 340 / opts.userImg.naturalHeight);
  const drawW = opts.userImg.naturalWidth * ratio;
  const drawH = opts.userImg.naturalHeight * ratio;
  ctx.drawImage(
    opts.userImg,
    56 + (340 - drawW) / 2,
    152 + (340 - drawH) / 2,
    drawW,
    drawH
  );
  ctx.restore();

  ctx.strokeStyle = '#D8E5DF';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(56, 152, 340, 340, 12);
  ctx.stroke();

  // Headline + story
  ctx.fillStyle = '#0F766E';
  ctx.font = '600 20px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('Shelter Twin matched locally in browser', 436, 196);

  ctx.fillStyle = '#112A22';
  ctx.font = '500 50px "Newsreader", Georgia, serif';
  ctx.fillText(
    `${sanitizePetName(opts.donorPetName)} funded ${sanitizePetName(opts.twin.name)}`,
    436,
    260,
    710
  );

  ctx.fillStyle = '#4C635B';
  ctx.font = '400 26px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(`${opts.milestoneLabel} · RM ${opts.amountRm.toFixed(2)}`, 436, 314);

  // Impact stats strip
  ctx.fillStyle = '#FFFFFF';
  ctx.beginPath();
  ctx.roundRect(436, 356, 708, 136, 12);
  ctx.fill();
  ctx.strokeStyle = '#D8E5DF';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  const riskPct = (opts.twin.long_stay_risk * 100).toFixed(0);
  const metrics = [
    { label: 'Twin long-stay risk', value: `${riskPct}%` },
    { label: 'Species & age', value: `${opts.twin.species}, ${opts.twin.age_months}m` },
    { label: 'Net to shelter (DuitNow)', value: '99.7%+' },
  ];
  metrics.forEach((m, idx) => {
    const x = 468 + idx * 230;
    ctx.fillStyle = '#4C635B';
    ctx.font = '500 16px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.fillText(m.label, x, 404);
    ctx.fillStyle = '#112A22';
    ctx.font = '600 32px "Newsreader", Georgia, serif';
    ctx.fillText(m.value, x, 452);
  });

  // Footer
  ctx.strokeStyle = '#D8E5DF';
  ctx.beginPath();
  ctx.moveTo(56, 558);
  ctx.lineTo(width - 56, 558);
  ctx.stroke();

  ctx.fillStyle = '#4C635B';
  ctx.font = '400 20px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(
    'Zero server GPU used ($0.00 inference). Share this card to help another overlooked rescue pet.',
    56,
    608
  );
  ctx.fillStyle = '#0F766E';
  ctx.font = '600 18px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText(`Pet ID: ${opts.twin.pet_id}`, width - 250, 608);
}

export function downloadCanvasPng(canvas: HTMLCanvasElement, filename: string): void {
  const link = document.createElement('a');
  link.download = filename;
  link.href = canvas.toDataURL('image/png');
  link.click();
}
