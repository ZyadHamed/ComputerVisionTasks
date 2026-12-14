import type { DetectedFace, RecognizedFace } from './face-lab.service';

export async function loadImage(blob: Blob): Promise<HTMLImageElement> {
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve();
      image.onerror = () => reject(new Error('The image could not be decoded for preview.'));
      image.src = url;
    });
    return image;
  } finally { URL.revokeObjectURL(url); }
}

export async function renderOverlay(
  source: Blob, faces: (DetectedFace | RecognizedFace)[], landmarks: boolean
): Promise<Blob> {
  const img = await loadImage(source);
  // Resize the preview only, never the image sent to the recognition algorithm.
  // All bounding boxes are still in original-image coordinates.
  const s = Math.min(1, 2048 / Math.max(img.naturalWidth, img.naturalHeight));
  const width = Math.max(1, Math.round(img.naturalWidth * s));
  const height = Math.max(1, Math.round(img.naturalHeight * s));
  const dataset = faces.length === 1 && faces[0].bbox === null;
  const enlargement = dataset ? Math.min(2048 / Math.max(width, height), Math.max(1, 260 / Math.min(width, height))) : 1;
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(width * enlargement));
  const photoHeight = Math.max(1, Math.round(height * enlargement));
  const fontSize = Math.max(12, Math.min(25, Math.round(Math.max(canvas.width, photoHeight) / 55)));
  const captionHeight = dataset ? fontSize + 20 : 0;
  canvas.height = photoHeight + captionHeight;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas rendering is unavailable.');
  ctx.drawImage(img, 0, 0, canvas.width, photoHeight);
  ctx.font = `600 ${fontSize}px system-ui, sans-serif`;
  ctx.textBaseline = 'top';
  const sx = canvas.width / img.naturalWidth;
  const sy = photoHeight / img.naturalHeight;
  for (const [i, face] of faces.entries()) {
    const recognition = 'recognized' in face;
    const color = recognition && !face.recognized ? '#e84755' : '#13b68b';
    const label = recognition
      ? `${face.name} (${face.similarity.toFixed(2)})`
      : `#${i + 1}${face.confidence !== null ? `  ${face.confidence.toFixed(2)}` : ''}`;
    if (!face.bbox) {
      ctx.fillStyle = '#18213b'; ctx.fillRect(0, photoHeight, canvas.width, captionHeight);
      ctx.fillStyle = '#ffffff'; ctx.fillText(label, 9, photoHeight + 10, Math.max(1, canvas.width - 18));
      continue;
    }
    const [x, y, w, h] = face.bbox;
    const px = x * sx, py = y * sy, pw = w * sx, ph = h * sy;
    ctx.lineWidth = Math.max(2, Math.round(fontSize / 7));
    ctx.strokeStyle = color; ctx.strokeRect(px, py, pw, ph);
    const tagWidth = Math.min(canvas.width, ctx.measureText(label).width + 12);
    const tx = Math.max(0, Math.min(canvas.width - tagWidth, px));
    const ty = Math.max(0, Math.min(photoHeight - fontSize - 6, py - fontSize - 6));
    ctx.fillStyle = color; ctx.fillRect(tx, ty, tagWidth, fontSize + 6);
    ctx.fillStyle = '#ffffff'; ctx.fillText(label, tx + 6, ty + 3, Math.max(1, tagWidth - 12));
    if (landmarks && 'landmarks' in face && face.landmarks) {
      for (const [lx, ly] of face.landmarks) {
        ctx.beginPath(); ctx.arc(lx * sx, ly * sy, Math.max(2, ctx.lineWidth * 1.5), 0, Math.PI * 2);
        ctx.fillStyle = '#f9c74f'; ctx.fill();
      }
    }
  }
  return new Promise<Blob>((resolve, reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Could not create preview PNG.')), 'image/png'));
}
