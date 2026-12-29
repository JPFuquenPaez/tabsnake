// Canvas board renderer (design §4.10). The frontend is a PURE renderer —
// all game logic is server-authoritative (design §4.1).

import { useEffect, useRef } from "react";
import type { Frame } from "./types";

export interface BoardCanvasProps {
  frame: Frame;
  width: number;                     // board columns (rules config)
  height: number;                     // board rows
  pixelSize?: number;                 // css px per cell
  dimmed?: boolean;
  showLabels?: boolean;
}

const GRID_BG = "#0b1020";
const GRID_LINE = "rgba(255,255,255,0.05)";
const SNAKE_HEAD = "#4ade80";
const SNAKE_BODY = "#22c55e";
const SNAKE_DEAD = "#6b7280";
const APPLE = "#f87171";

export function BoardCanvas({ frame, width, height, pixelSize = 8, dimmed }: BoardCanvasProps) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = width * pixelSize;
    const h = height * pixelSize;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // background + grid
    ctx.fillStyle = dimmed ? "#070a14" : GRID_BG;
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = GRID_LINE;
    ctx.lineWidth = 1;
    for (let x = 0; x <= width; x++) {
      ctx.beginPath();
      ctx.moveTo(x * pixelSize + 0.5, 0);
      ctx.lineTo(x * pixelSize + 0.5, h);
      ctx.stroke();
    }
    for (let y = 0; y <= height; y++) {
      ctx.beginPath();
      ctx.moveTo(0, y * pixelSize + 0.5);
      ctx.lineTo(w, y * pixelSize + 0.5);
      ctx.stroke();
    }

    // apple
    if (frame.apple) {
      ctx.fillStyle = APPLE;
      ctx.beginPath();
      ctx.arc(
        (frame.apple[0] + 0.5) * pixelSize,
        (frame.apple[1] + 0.5) * pixelSize,
        pixelSize * 0.35,
        0,
        Math.PI * 2,
      );
      ctx.fill();
    }

    // snake
    const bodyColor = frame.alive ? SNAKE_BODY : SNAKE_DEAD;
    frame.snake.forEach(([x, y], i) => {
      const alpha = frame.alive ? 1 : 0.55;
      ctx.globalAlpha = alpha;
      ctx.fillStyle = i === 0 ? (frame.alive ? SNAKE_HEAD : SNAKE_DEAD) : bodyColor;
      ctx.fillRect(x * pixelSize + 0.5, y * pixelSize + 0.5, pixelSize - 1, pixelSize - 1);
    });
    ctx.globalAlpha = 1;
  }, [frame, width, height, pixelSize, dimmed]);

  return (
    <canvas
      ref={ref}
      style={{
        width: width * pixelSize,
        height: height * pixelSize,
        display: "block",
        borderRadius: 4,
        imageRendering: "pixelated",
      }}
    />
  );
}

/** Direction heading — used for the focus view's tick history. */
export function arrowFor(move: string): string {
  switch (move) {
    case "up": return "↑";
    case "down": return "↓";
    case "left": return "←";
    case "right": return "→";
    default: return "·";
  }
}
