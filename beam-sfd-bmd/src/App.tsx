import React, { useMemo, useState, useRef, useEffect } from "react";

// --- Beam SFD & BMD (Event-based) ---
// Supports: Simply Supported, Cantilever (left/right), Propped cantilever (fixed left + support right),
// Overhang (right), Overhang (left), Overhang (both)
// Loads: Multiple point loads + UDL segments + point moments (with direction). Preview modals with zoom/pan. Tailwind UI.

// ---------- Types ----------
type Units = {
  length: "m" | "mm";
  force: "kN" | "N";
  moment: "kN·m" | "N·m";
};

type SupportType =
  | "ss"
  | "cantilever_left"
  | "cantilever_right"
  | "propped_left"
  | "overhang_right"
  | "overhang_left"
  | "overhang_both";

type LoadPoint = { kind: "point"; P: number; x: number }; // downward +
type LoadUDL = { kind: "udl"; w: number; a: number; b: number };
// point moment with explicit direction (ccw = negative, cw = positive).
// dir optional so internal code can pass a signed M directly.
type LoadMoment = { kind: "moment"; M: number; x: number; dir?: "ccw" | "cw" };

type Load = LoadPoint | LoadUDL | LoadMoment;

type Problem = {
  support: SupportType;
  L: number;
  a?: number;
  b?: number;
  loads: Load[];
  units: Units;
  EI?: number;
};

type Jump = { x: number; Vbefore: number; Vafter: number };

type SolverOutput = {
  support: SupportType;
  RA?: number;
  RB?: number;
  Rfix?: number;
  Mfix?: number;
  pointsV: { x: number; V: number }[];
  pointsM: { x: number; M: number }[];
  jumps: Jump[];
  Mmax: { x: number; M: number };
};

// ---------- Utility helpers ----------
const EPS = 1e-9;
function near(a: number, b: number, eps = EPS) {
  return Math.abs(a - b) <= eps;
}
function clamp01(x: number, min: number, max: number) {
  return Math.max(min, Math.min(max, x));
}
function format(num: number, digits = 3) {
  if (!isFinite(num)) return "-";
  return Number(num.toFixed(digits)).toString();
}
function pathFrom(
  points: { x: number; y: number }[],
  xScale: (x: number) => number,
  yScale: (y: number) => number
) {
  if (points.length === 0) return "";
  return points
    .map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.x)},${yScale(p.y)}`)
    .join(" ");
}

// Convert possibly-directed LoadMoment into signed moment value
// New convention: counter-clockwise (ccw) -> NEGATIVE, clockwise (cw) -> POSITIVE.
// If dir is undefined we treat ld.M as already signed (for internal usage).
function signedMomentOf(ld: Load): number {
  if (ld.kind !== "moment") return 0;
  const lm = ld as LoadMoment;
  if (lm.dir === undefined) return lm.M;
  // cw -> positive, ccw -> negative
  return lm.dir === "cw" ? lm.M : -lm.M;
}

// ---------- Core solver (event-based; all support modes except removed fixed-both) ----------
function solveEventBased(problem: Problem): SolverOutput {
  const { L, loads, support } = problem;
  if (L <= 0) throw new Error("Span L must be > 0");

  // Consolidate totals (downward +)
  let total = 0; // ∑P (downward positive)
  let momentAbout0 = 0; // ∑(P * x) about left end (x=0)
  for (const ld of loads) {
    if (ld.kind === "point") {
      if (ld.x < -EPS || ld.x > L + EPS) throw new Error("Point load outside span");
      total += ld.P;
      momentAbout0 += ld.P * ld.x;
    } else if (ld.kind === "udl") {
      const a = clamp01(ld.a, 0, L),
        bb = clamp01(ld.b, 0, L);
      if (bb < a + EPS) continue;
      const W = ld.w * (bb - a);
      const xbar = a + (bb - a) / 2;
      total += W;
      momentAbout0 += W * xbar;
    } else if (ld.kind === "moment") {
      const sm = signedMomentOf(ld);
      // point moment contributes directly to internal moment about left
      momentAbout0 += sm;
    }
  }

  const originalLoads: Load[] = [...loads];
  const effLoads: Load[] = [...loads];

  // Reactions / fixed-end moment
  let RA: number | undefined,
    RB: number | undefined,
    Rfix: number | undefined,
    Mfix: number | undefined;

  if (support === "ss") {
    RB = momentAbout0 / L;
    RA = total - RB;
  } else if (support === "cantilever_left") {
    Rfix = total;
    Mfix = -momentAbout0;
  } else if (support === "cantilever_right") {
    Rfix = total;
    let mRight = 0;
    for (const ld of loads) {
      if (ld.kind === "point") mRight += ld.P * (L - clamp01(ld.x, 0, L));
      else if (ld.kind === "udl") {
        const a = clamp01(ld.a, 0, L),
          bb = clamp01(ld.b, 0, L);
        if (bb < a + EPS) continue;
        const W = ld.w * (bb - a);
        const xbar = a + (bb - a) / 2;
        mRight += W * (L - xbar);
      } else if (ld.kind === "moment") {
        const sm = signedMomentOf(ld);
        mRight += sm;
      }
    }
    Mfix = -mRight;
  } else if (support === "overhang_right") {
    const b = problem.b ?? 0.7 * L;
    if (!(b > 0 && b < L)) throw new Error("For overhang_right, set b between 0 and L");
    RB = momentAbout0 / b;
    RA = total - RB;
    effLoads.push({ kind: "point", P: -(RB as number), x: b });
  } else if (support === "overhang_left") {
    const a = problem.a ?? 0.3 * L;
    if (!(a > 0 && a < L)) throw new Error(
      "For overhang_left, set a between 0 and L"
    );
    let momentAboutA = 0;
    for (const ld of loads) {
      if (ld.kind === "point") momentAboutA += ld.P * (clamp01(ld.x, 0, L) - a);
      else if (ld.kind === "udl") {
        const aa = clamp01(ld.a, 0, L),
          bb = clamp01(ld.b, 0, L);
        if (bb < aa + EPS) continue;
        const W = ld.w * (bb - aa);
        const xbar = aa + (bb - aa) / 2;
        momentAboutA += W * (xbar - a);
      } else if (ld.kind === "moment") {
        const sm = signedMomentOf(ld);
        momentAboutA += sm;
      }
    }
    RB = momentAboutA / (L - a);
    RA = total - RB;
    effLoads.push({ kind: "point", P: -(RA as number), x: a });
    effLoads.push({ kind: "point", P: -(RB as number), x: L });
  } else if (support === "overhang_both") {
    const a = problem.a ?? 0.2 * L;
    const b = problem.b ?? 0.8 * L;
    if (!(a > 0 && b > a && b < L))
      throw new Error("For overhang_both, require 0 < a < b < L");
    let momentAboutA = 0;
    for (const ld of loads) {
      if (ld.kind === "point") momentAboutA += ld.P * (clamp01(ld.x, 0, L) - a);
      else if (ld.kind === "udl") {
        const aa = clamp01(ld.a, 0, L),
          bb = clamp01(ld.b, 0, L);
        if (bb < aa + EPS) continue;
        const W = ld.w * (bb - aa);
        const xbar = aa + (bb - aa) / 2;
        momentAboutA += W * (xbar - a);
      } else if (ld.kind === "moment") {
        const sm = signedMomentOf(ld);
        momentAboutA += sm;
      }
    }
    RB = momentAboutA / (b - a);
    RA = total - RB;
    effLoads.push({ kind: "point", P: -(RA as number), x: a });
    effLoads.push({ kind: "point", P: -(RB as number), x: b });
  } else {
    // propped_left handled by wrapper
  }

  // --- only classify endpoint point loads as "support loads" when that endpoint is actually a support
  const leftIsSupport = [
    "ss",
    "cantilever_left",
    "propped_left",
    "overhang_right",
  ].includes(support);
  const rightIsSupport = [
    "ss",
    "cantilever_right",
    "propped_left",
    "overhang_left",
  ].includes(support);

  let supportLoadLeft = 0;
  let supportLoadRight = 0;
  for (const ld of originalLoads) {
    if (ld.kind === "point") {
      if (leftIsSupport && near(ld.x, 0)) supportLoadLeft += ld.P;
      if (rightIsSupport && near(ld.x, L)) supportLoadRight += ld.P;
    }
  }

  // Breakpoints (endpoints and load boundaries)
  const breaks = new Set<number>([0, L]);
  for (const ld of effLoads) {
    if (ld.kind === "point") breaks.add(clamp01(ld.x, 0, L));
    else if (ld.kind === "udl") {
      breaks.add(clamp01(ld.a, 0, L));
      breaks.add(clamp01(ld.b, 0, L));
    } else if (ld.kind === "moment") {
      breaks.add(clamp01(ld.x, 0, L));
    }
  }
  const xs = Array.from(breaks).sort((a, b) => a - b);

  function wOn(mid: number) {
    let w = 0;
    for (const ld of effLoads) {
      if (ld.kind === "udl") {
        const a = clamp01(ld.a, 0, L),
          bb = clamp01(ld.b, 0, L);
        if (mid >= a - EPS && mid <= bb + EPS) w += ld.w;
      }
    }
    return w;
  }

  const pointsV: { x: number; V: number }[] = [];
  const pointsM: { x: number; M: number }[] = [];
  const jumps: Jump[] = [];

  // Initial conditions at x = 0
  let VPrev: number, MPrev: number;
  if (support === "ss") {
    const RA_val = RA ?? 0;
    VPrev = RA_val - supportLoadLeft;
    MPrev = 0;
  } else if (support === "cantilever_left") {
    const Rfix_val = Rfix ?? 0;
    VPrev = Rfix_val - supportLoadLeft;
    MPrev = Mfix as number;
  } else if (support === "cantilever_right") {
    VPrev = 0;
    MPrev = 0;
  } else if (support === "overhang_right") {
    const RA_val = RA ?? 0;
    VPrev = RA_val - supportLoadLeft;
    MPrev = 0;
  } else if (support === "overhang_left") {
    VPrev = 0;
    MPrev = 0;
  } else {
    // propped_left, overhang_both
    VPrev = 0;
    MPrev = 0;
  }

  pointsV.push({ x: 0, V: VPrev });
  pointsM.push({ x: 0, M: MPrev });
  let best = { x: 0, M: MPrev };

  for (let i = 0; i < xs.length - 1; i++) {
    const x0 = xs[i],
      x1 = xs[i + 1];
    if (x1 - x0 <= EPS) continue;

    // Sum point loads at x0 (if any)
    let P_here = 0;
    let M_here = 0;
    for (const ld of effLoads) {
      if (ld.kind === "point" && near(ld.x, x0)) P_here += ld.P;
      else if (ld.kind === "moment" && near(ld.x, x0)) M_here += signedMomentOf(ld);
    }

    // Handle point moment jump first (does not change shear)
    if (Math.abs(M_here) > EPS) {
      pointsM.push({ x: x0, M: MPrev });
      MPrev = MPrev + M_here;
      pointsM.push({ x: x0, M: MPrev });
      if (Math.abs(MPrev) > Math.abs(best.M)) best = { x: x0, M: MPrev };
      // shear unchanged
      pointsV.push({ x: x0, V: VPrev });
    }

    if (Math.abs(P_here) > EPS) {
      // Skip jump at left endpoint only if left endpoint was a support and that load was classified as supportLoadLeft
      if (near(x0, 0) && leftIsSupport && Math.abs(supportLoadLeft) > EPS) {
        // treated by reaction, skip interior jump
      }
      // Skip jump at right endpoint only if right endpoint was a support and that load was classified as supportLoadRight
      else if (near(x0, L) && rightIsSupport && Math.abs(supportLoadRight) > EPS) {
        // treated by reaction, skip interior jump
      } else {
        const Vbefore = VPrev;
        const Vafter = VPrev - P_here;
        jumps.push({ x: x0, Vbefore, Vafter });
        pointsV.push({ x: x0, V: Vbefore });
        pointsV.push({ x: x0, V: Vafter });
        pointsM.push({ x: x0, M: MPrev });
        VPrev = Vafter;
      }
    }

    const mid = (x0 + x1) / 2;
    const w = wOn(mid);
    const dx = x1 - x0;
    const sub = Math.max(2, Math.min(16, Math.ceil((dx / L) * 32)));

    // sample inside interval
    for (let s = 1; s <= sub; s++) {
      const t = (s / sub) * dx;
      const x = x0 + t;
      const V = VPrev - w * t;
      const M = MPrev + VPrev * t - 0.5 * w * t * t;
      pointsV.push({ x, V });
      pointsM.push({ x, M });
      if (Math.abs(M) > Math.abs(best.M)) best = { x, M };
    }

    // end-of-interval values (just before next breakpoint)
    const Vminus = VPrev - w * dx;
    const Mminus = MPrev + VPrev * dx - 0.5 * w * dx * dx;

    // check zero crossing
    if (Math.abs(w) > EPS) {
      const tZero = VPrev / w;
      if (tZero > 0 && tZero < dx + EPS) {
        const xZero = x0 + tZero;
        const Mzero =
          MPrev + VPrev * tZero - 0.5 * w * tZero * tZero;
        pointsM.push({ x: xZero, M: Mzero });
        pointsV.push({ x: xZero, V: 0 });
        if (Math.abs(Mzero) > Math.abs(best.M)) best = { x: xZero, M: Mzero };
      }
    }

    VPrev = Vminus;
    MPrev = Mminus;
  }

  // --- Post-process moments: sort & dedupe carefully to preserve *jumps*
  pointsM.sort((a, b) => a.x - b.x);

  // Keep consecutive points with the same x if their M differs (we want a vertical jump).
  // Only drop duplicates when both x and M are essentially identical.
  const dedupM: { x: number; M: number }[] = [];
  for (const p of pointsM) {
    if (
      dedupM.length > 0 &&
      near(dedupM[dedupM.length - 1].x, p.x) &&
      near(dedupM[dedupM.length - 1].M, p.M)
    ) {
      // exact duplicate (both x and M same) — skip
      continue;
    } else {
      dedupM.push(p);
    }
  }
  pointsM.length = 0;
  pointsM.push(...dedupM);

  // sort V points (keep duplicates for jumps)
  pointsV.sort((a, b) => a.x - b.x);

  // final anchor at x=L (and adjust final shear if a right-end support load was classified)
  if (
    support === "ss" ||
    support === "cantilever_left" ||
    support === "cantilever_right" ||
    support === "overhang_right" ||
    support === "overhang_left" ||
    support === "overhang_both"
  ) {
    const finalV =
      (typeof VPrev === "number" ? VPrev : 0) - supportLoadRight;
    pointsM.push({ x: L, M: 0 });
    pointsV.push({ x: L, V: finalV });
    VPrev = finalV;
    MPrev = 0;
  }

  // recompute best M from cleaned pointsM
  if (pointsM.length > 0) {
    best = pointsM.reduce(
      (acc, p) => (Math.abs(p.M) > Math.abs(acc.M) ? p : acc),
      best
    );
    const last = pointsM[pointsM.length - 1];
    if (Math.abs(last.M) < 1e-9) last.M = 0;
  }

  return { support, RA, RB, Rfix, Mfix, pointsV, pointsM, jumps, Mmax: best };
}

// ---------- Wrapper to handle propped cantilever (indeterminate) ----------
function solveWithProppedLeft(problem: Problem): SolverOutput {
  const { L, loads } = problem;
  const EI = problem.EI ?? 1e6; // default stiffness (tune as needed)

  function makeCandidateProblem(R: number): Problem {
    const newLoads: Load[] = [
      ...problem.loads,
      { kind: "point", P: -R, x: L },
    ];
    return { ...problem, support: "cantilever_left", loads: newLoads, EI };
  }

  function deflectionAtL(R: number): number {
    const candidate = makeCandidateProblem(R);
    const out = solveEventBased(candidate);
    const pts = out.pointsM.sort((a, b) => a.x - b.x);
    if (pts.length === 0) return 0;
    const theta: number[] = [0];
    const v: number[] = [0];
    for (let i = 0; i < pts.length - 1; i++) {
      const x0 = pts[i].x,
        x1 = pts[i + 1].x;
      const M0 = pts[i].M,
        M1 = pts[i + 1].M;
      const dx = x1 - x0;
      const dtheta = ((M0 + M1) / 2) * dx / EI;
      theta.push(theta[theta.length - 1] + dtheta);
      const vprev = v[v.length - 1];
      const thetaprev = theta[theta.length - 2];
      const thetanew = theta[theta.length - 1];
      const dv = ((thetaprev + thetanew) / 2) * dx;
      v.push(vprev + dv);
    }
    return v[v.length - 1];
  }

  let totalDown = 0;
  for (const ld of loads) {
    if (ld.kind === "point") totalDown += ld.P;
    else if (ld.kind === "udl")
      totalDown +=
        ld.w *
        Math.max(0, clamp01(ld.b, 0, L) - clamp01(ld.a, 0, L));
  }
  const scale = Math.max(1, Math.abs(totalDown), 1);

  let low = -10 * scale;
  let high = 10 * scale;
  let vLow = deflectionAtL(low);
  let vHigh = deflectionAtL(high);

  let attempts = 0;
  while (vLow * vHigh > 0 && attempts < 40) {
    attempts++;
    low *= 2;
    high *= 2;
    vLow = deflectionAtL(low);
    vHigh = deflectionAtL(high);
  }
  if (vLow * vHigh > 0) {
    throw new Error(
      "Could not bracket support reaction for propped cantilever (try adjusting EI or loads)"
    );
  }

  let Rsol = 0;
  for (let iter = 0; iter < 60; iter++) {
    const mid = 0.5 * (low + high);
    const vmid = deflectionAtL(mid);
    if (Math.abs(vmid) < 1e-9) {
      Rsol = mid;
      break;
    }
    if (vLow * vmid <= 0) {
      high = mid;
      vHigh = vmid;
    } else {
      low = mid;
      vLow = vmid;
    }
    Rsol = mid;
  }

  const finalProblem = makeCandidateProblem(Rsol);
  const out = solveEventBased(finalProblem);
  out.RB = Rsol;
  return out;
}

// ---------- Zoom & Pan / UI primitives ----------
function useWheelZoomPan(initial = { x: 0, y: 0, k: 1 }) {
  const [t, setT] = useState(initial);
  const panning = useRef(false);
  const last = useRef({ x: 0, y: 0 });
  const onWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const scaleBy = 1.05;
    const { offsetX, offsetY, deltaY } = e.nativeEvent as WheelEvent;
    const dir = deltaY > 0 ? 1 : -1;
    const k2 = Math.min(
      6,
      Math.max(0.5, t.k * (dir > 0 ? 1 / scaleBy : scaleBy))
    );
    const x = offsetX - (offsetX - t.x) * (k2 / t.k);
    const y = offsetY - (offsetY - t.y) * (k2 / t.k);
    setT({ x, y, k: k2 });
  };
  const onMouseDown = (e: React.MouseEvent) => {
    panning.current = true;
    last.current = { x: e.clientX, y: e.clientY };
  };
  const onMouseMove = (e: React.MouseEvent) => {
    if (!panning.current) return;
    const dx = e.clientX - last.current.x;
    const dy = e.clientY - last.current.y;
    last.current = { x: e.clientX, y: e.clientY };
    setT((s) => ({ ...s, x: s.x + dx, y: s.y + dy }));
  };
  const onMouseUp = () => {
    panning.current = false;
  };
  const onMouseLeave = () => {
    panning.current = false;
  };
  return { t, setT, onWheel, onMouseDown, onMouseMove, onMouseUp, onMouseLeave };
}

function PreviewModal({
  title,
  children,
  onClose,
}: {
  title: string;
  children: React.ReactNode;
  onClose: () => void;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="fixed inset-0 z-50">
      <div className="absolute inset-0 bg-black/60" onClick={onClose} />
      <div className="absolute inset-0 flex items-center justify-center p-4">
        <div className="bg-white rounded-2xl shadow-2xl w-full max-w-6xl max-h-[90vh] flex flex-col">
          <div className="flex items-center justify-between p-3 border-b">
            <h3 className="font-semibold">{title}</h3>
            <button
              onClick={onClose}
              className="rounded-md px-3 py-1 bg-gray-900 text-white"
            >
              Close
            </button>
          </div>
          <div className="p-3 overflow-hidden flex-1">{children}</div>
        </div>
      </div>
    </div>
  );
}

function ZoomSVG({
  viewBox,
  height,
  children,
}: {
  viewBox: string;
  height: number;
  children: React.ReactNode;
}) {
  const { t, setT, onWheel, onMouseDown, onMouseMove, onMouseUp, onMouseLeave } =
    useWheelZoomPan();
  const reset = () => setT({ x: 0, y: 0, k: 1 });
  return (
    <div className="relative">
      <svg
        viewBox={viewBox}
        width="100%"
        height={height}
        className="w-full bg-white border rounded-xl"
        onWheel={onWheel}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onMouseLeave={onMouseLeave}
        style={{ cursor: "grab" }}
      >
        <g transform={`translate(${t.x},${t.y}) scale(${t.k})`}>{children}</g>
      </svg>
      {(t.k !== 1 || t.x !== 0 || t.y !== 0) && (
        <button
          onClick={reset}
          className="absolute top-2 right-2 bg-white/90 border rounded-md px-2 py-1 text-xs shadow"
        >
          Reset view
        </button>
      )}
      <div className="absolute bottom-2 left-2 text-[11px] bg-white/90 border rounded px-2 py-0.5 shadow">
        Scroll to zoom • Drag to pan • Esc to close
      </div>
    </div>
  );
}

// ---------- Axis & glyphs ----------
function XAxisTicks({
  L,
  xScale,
  y,
  units = "m",
}: {
  L: number;
  xScale: (x: number) => number;
  y: number;
  units?: string;
}) {
  const ticks = [0, 0.25 * L, 0.5 * L, 0.75 * L, L];
  return (
    <g>
      {ticks.map((tx, i) => (
        <g key={i}>
          <line
            x1={xScale(tx)}
            y1={y - 6}
            x2={xScale(tx)}
            y2={y + 6}
            stroke="currentColor"
            strokeWidth={1}
          />
          <text
            x={xScale(tx)}
            y={y + 16}
            fontSize={10}
            textAnchor="middle"
          >
            {format(tx)}
            {i === ticks.length - 1 ? ` ${units}` : ""}
          </text>
        </g>
      ))}
      <text x={xScale(L)} y={y + 30} fontSize={10}>
        x ({units})
      </text>
    </g>
  );
}

function LoadArrow({ x, y = 24, label }: { x: number; y?: number; label?: string }) {
  return (
    <g>
      <line
        x1={x}
        y1={y}
        x2={x}
        y2={y + 28}
        stroke="currentColor"
        strokeWidth={2}
      />
      <polygon
        points={`${x - 5},${y + 28} ${x + 5},${y + 28} ${x},${y + 36}`}
        fill="currentColor"
      />
      {label && (
        <text x={x + 6} y={y + 12} fontSize={12}>
          {label}
        </text>
      )}
    </g>
  );
}
function UDLArrows({
  a,
  b,
  y = 24,
  n = 10,
  label,
}: {
  a: number;
  b: number;
  y?: number;
  n?: number;
  label?: string;
}) {
  const xs = Array.from({ length: n }, (_, i) => a + ((i + 0.5) / n) * (b - a));
  return (
    <g>
      {xs.map((xx, i) => (
        <g key={i}>
          <line
            x1={xx}
            y1={y}
            x2={xx}
            y2={y + 22}
            stroke="currentColor"
            strokeWidth={1.5}
          />
          <polygon
            points={`${xx - 4},${y + 22} ${xx + 4},${y + 22} ${xx},${y + 28}`}
            fill="currentColor"
          />
        </g>
      ))}
      {label && (
        <text
          x={(a + b) / 2}
          y={y - 6}
          fontSize={12}
          textAnchor="middle"
        >
          {label}
        </text>
      )}
    </g>
  );
}
function SupportPin({ x, y }: { x: number; y: number }) {
  return (
    <g>
      <polygon
        points={`${x - 10},${y} ${x + 10},${y} ${x},${y - 10}`}
        fill="currentColor"
        opacity={0.85}
      />
      <line
        x1={x - 14}
        y1={y}
        x2={x + 14}
        y2={y}
        stroke="currentColor"
        strokeWidth={2}
      />
    </g>
  );
}
function SupportFixedLeft({ x, y, h = 28 }: { x: number; y: number; h?: number }) {
  return (
    <g>
      <rect
        x={x - 6}
        y={y - h}
        width={8}
        height={h}
        fill="currentColor"
        opacity={0.2}
      />
      {[0, 5, 10, 15, 20, 25].map((dy, i) => (
        <line
          key={i}
          x1={x - 6}
          y1={y - dy}
          x2={x + 2}
          y2={y - dy - 8}
          stroke="currentColor"
          strokeWidth={1}
        />
      ))}
      <line
        x1={x}
        y1={y}
        x2={x + 16}
        y2={y}
        stroke="currentColor"
        strokeWidth={2}
      />
    </g>
  );
}
function SupportFixedRight({
  x,
  y,
  h = 28,
}: {
  x: number;
  y: number;
  h?: number;
}) {
  return (
    <g>
      <rect
        x={x - 2}
        y={y - h}
        width={8}
        height={h}
        fill="currentColor"
        opacity={0.2}
      />
      {[0, 5, 10, 15, 20, 25].map((dy, i) => (
        <line
          key={i}
          x1={x + 6}
          y1={y - dy}
          x2={x - 2}
          y2={y - dy - 8}
          stroke="currentColor"
          strokeWidth={1}
        />
      ))}
      <line
        x1={x - 16}
        y1={y}
        x2={x}
        y2={y}
        stroke="currentColor"
        strokeWidth={2}
      />
    </g>
  );
}

// ---------- NEW: Moment glyph component (improved visual) ----------
function MomentGlyph({
  x,
  label,
  signed,
}: {
  x: number;
  label?: string;
  signed: number;
}) {
  // signed < 0  => CCW (your convention)  => arrow on RIGHT, arc bulges UP
  // signed >= 0 => CW  => arrow on LEFT, arc bulges DOWN
  const isCCW = signed < 0;
  const startX = x - 10;
  const endX = x + 10;

  // baseline for the glyph
  const yBase = 32;

  // control point Y moves the arc above (smaller Y) or below (larger Y) the baseline
  const controlYOffset = 12;
  const controlY = isCCW ? yBase - controlYOffset : yBase + controlYOffset;

  // quadratic bezier
  const pathD = `M ${startX} ${yBase} Q ${x} ${controlY} ${endX} ${yBase}`;

  // Arrow position
  const arrowPoints = isCCW
    ? `${endX - 6},${yBase - 4} ${endX + 2},${yBase} ${endX - 6},${yBase + 4}`
    : `${startX + 6},${yBase - 4} ${startX - 2},${yBase} ${startX + 6},${yBase + 4}`;

  const labelX = isCCW ? endX + 14 : startX - 18;
  const labelAnchor = isCCW ? "start" : "end";
  const labelY = yBase - 8;

  return (
    <g>
      <path d={pathD} stroke="currentColor" strokeWidth={1.5} fill="none" />
      <polygon points={arrowPoints} fill="currentColor" />
      {label && (
        <text x={labelX} y={labelY} fontSize={11} textAnchor={labelAnchor}>
          {label}
        </text>
      )}
    </g>
  );
}

// ---------- Main Component ----------
export default function App() {
  const [problem, setProblem] = useState<Problem>({
    support: "ss",
    L: 6,
    a: 1.2,
    b: 4.8,
    loads: [
      { kind: "point", P: 10, x: 2 },
      { kind: "moment", M: 5, x: 3, dir: "ccw" },
      { kind: "udl", w: 2, a: 1.2, b: 4.8 },
    ],
    units: { length: "m", force: "kN", moment: "kN·m" },
    EI: 1e6,
  });

  const [error, setError] = useState<string | null>(null);
  const [showSFD, setShowSFD] = useState(false);
  const [showBMD, setShowBMD] = useState(false);

  const out = useMemo(() => {
    try {
      setError(null);
      if (problem.support === "propped_left") {
        return solveWithProppedLeft(problem);
      } else {
        return solveEventBased(problem);
      }
    } catch (e: unknown) {
      if (
        typeof e === "object" &&
        e !== null &&
        "message" in e &&
        typeof (e as { message?: string }).message === "string"
      ) {
        setError((e as { message: string }).message);
      } else {
        setError("Invalid input");
      }
      return null;
    }
  }, [problem]);

  // thumbnail sizing
  const pad = 32;
  const width = 780;
  const height = 260;
  const xScale = (x: number) => pad + (x / problem.L) * (width - 2 * pad);
  const yScaleV = (V: number) => {
    if (!out) return height / 2;
    const vmax = Math.max(1, ...out.pointsV.map((p) => Math.abs(p.V)));
    return (
      height / 2 -
      (V / (1.2 * vmax)) * (height / 2 - pad)
    );
  };
  const yScaleM = (M: number) => {
    if (!out) return height / 2;
    const mmax = Math.max(1, ...out.pointsM.map((p) => Math.abs(p.M)));
    return (
      height / 2 -
      (M / (1.2 * mmax)) * (height / 2 - pad)
    );
  };

  const supportLabel =
    problem.support === "ss"
      ? "Simply supported beam"
      : problem.support === "cantilever_left"
      ? "Cantilever (fixed at left)"
      : problem.support === "cantilever_right"
      ? "Cantilever (fixed at right)"
      : problem.support === "propped_left"
      ? "Propped cantilever (fixed left, support right)"
      : problem.support === "overhang_right"
      ? `Overhang (right support at b=${format(
          problem.b ?? 0
        )} ${problem.units.length})`
      : problem.support === "overhang_left"
      ? `Overhang (left support at a=${format(
          problem.a ?? 0
        )} ${problem.units.length})`
      : `Overhang (both) — supports at a=${format(
          problem.a ?? 0
        )}, b=${format(problem.b ?? 0)} ${problem.units.length}`;

  return (
    <div className="p-6 bg-gray-50 min-h-screen text-gray-900">
      <div className="max-w-6xl mx-auto space-y-6">
        <header className="flex items-center justify-between">
          <h1 className="text-2xl font-bold">
            Beam SFD & BMD – Point Loads + UDL + Moments
          </h1>
          <span className="text-sm text-gray-500">{supportLabel}</span>
        </header>

        {/* Controls */}
        <div className="bg-white rounded-2xl shadow p-4 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-9 gap-4 items-end">
            <label className="block md:col-span-3">
              <span className="text-sm text-gray-700">Support type</span>
              <select
                value={problem.support}
                onChange={(e) =>
                  setProblem((s) => ({
                    ...s,
                    support: e.target.value as SupportType,
                  }))
                }
                className="mt-1 w-full rounded-xl border border-gray-300 px-3 py-2"
              >
                <option value="ss">Simply supported</option>
                <option value="cantilever_left">
                  Cantilever (fixed at left)
                </option>
                <option value="cantilever_right">
                  Cantilever (fixed at right)
                </option>
                <option value="propped_left">
                  Propped cantilever (fixed left, support right)
                </option>
                <option value="overhang_right">
                  Overhang (right support inside span)
                </option>
                <option value="overhang_left">
                  Overhang (left support inside span)
                </option>
                <option value="overhang_both">Overhang (both ends)</option>
              </select>
            </label>
            <Field
              className="md:col-span-2"
              label={`Total length L (${problem.units.length})`}
              value={problem.L}
              onChange={(v) =>
                setProblem((s) => ({
                  ...s,
                  L: v,
                }))
              }
              min={0.1}
              step={0.1}
            />
            {(problem.support === "overhang_right" ||
              problem.support === "overhang_both") && (
              <Field
                className="md:col-span-2"
                label={`b (${problem.units.length})`}
                value={problem.b ?? 0}
                onChange={(v) =>
                  setProblem((s) => ({
                    ...s,
                    b: v,
                  }))
                }
                min={0.1}
                max={problem.L - 0.1}
                step={0.1}
              />
            )}
            {(problem.support === "overhang_left" ||
              problem.support === "overhang_both") && (
              <Field
                className="md:col-span-2"
                label={`a (${problem.units.length})`}
                value={problem.a ?? 0}
                onChange={(v) =>
                  setProblem((s) => ({
                    ...s,
                    a: v,
                  }))
                }
                min={0.1}
                max={
                  problem.support === "overhang_both"
                    ? (problem.b ?? problem.L) - 0.1
                    : problem.L - 0.1
                }
                step={0.1}
              />
            )}
            <div className="md:col-span-1">
              <button
                onClick={() =>
                  setProblem((s) => ({
                    ...s,
                    loads: [
                      { kind: "point", P: 10, x: 2 },
                      { kind: "udl", w: 3, a: 1, b: 4 },
                    ],
                  }))
                }
                className="w-full rounded-xl px-3 py-2 bg-gray-900 text-white hover:bg-gray-800"
              >
                Preset
              </button>
            </div>
          </div>

          {/* Loads editor */}
          <div className="space-y-3">
            <h3 className="font-semibold">Loads</h3>

            {problem.loads.map((ld, idx) => (
              <div
                key={idx}
                className="grid grid-cols-1 md:grid-cols-14 gap-2 items-center bg-gray-50/70 rounded-xl p-3"
              >
                {ld.kind === "point" ? (
                  <>
                    <div className="md:col-span-2">
                      <span className="text-sm font-medium">Point Load</span>
                    </div>
                    <Field
                      className="md:col-span-3"
                      label={`P (${problem.units.force})`}
                      value={ld.P}
                      onChange={(v) =>
                        updateLoad(idx, { ...ld, P: v } as LoadPoint)
                      }
                      step={0.1}
                    />
                    <Field
                      className="md:col-span-4"
                      label={`x (${problem.units.length})`}
                      value={ld.x}
                      onChange={(v) =>
                        updateLoad(idx, { ...ld, x: v } as LoadPoint)
                      }
                      min={0}
                      max={problem.L}
                      step={0.1}
                    />
                  </>
                ) : ld.kind === "udl" ? (
                  <>
                    <div className="md:col-span-2">
                      <span className="text-sm font-medium">UDL</span>
                    </div>
                    <Field
                      className="md:col-span-3"
                      label={`w (${problem.units.force}/${problem.units.length})`}
                      value={ld.w}
                      onChange={(v) =>
                        updateLoad(idx, { ...ld, w: v } as LoadUDL)
                      }
                      step={0.1}
                    />
                    <Field
                      className="md:col-span-3"
                      label={`a (${problem.units.length})`}
                      value={ld.a}
                      onChange={(v) =>
                        updateLoad(idx, { ...ld, a: v } as LoadUDL)
                      }
                      min={0}
                      max={problem.L}
                      step={0.1}
                    />
                    <Field
                      className="md:col-span-3"
                      label={`b (${problem.units.length})`}
                      value={ld.b}
                      onChange={(v) =>
                        updateLoad(idx, { ...ld, b: v } as LoadUDL)
                      }
                      min={0}
                      max={problem.L}
                      step={0.1}
                    />
                  </>
                ) : (
                  <>
                    <div className="md:col-span-2">
                      <span className="text-sm font-medium">Point Moment</span>
                    </div>
                    <Field
                      className="md:col-span-3"
                      label={`M (${problem.units.moment})`}
                      value={ld.M}
                      onChange={(v) =>
                        updateLoad(idx, { ...ld, M: v } as LoadMoment)
                      }
                      step={0.1}
                    />
                    <Field
                      className="md:col-span-4"
                      label={`x (${problem.units.length})`}
                      value={ld.x}
                      onChange={(v) =>
                        updateLoad(idx, { ...ld, x: v } as LoadMoment)
                      }
                      min={0}
                      max={problem.L}
                      step={0.1}
                    />
                    <label className="block md:col-span-3">
                      <span className="text-sm text-gray-700">Direction</span>
                      <select
                        value={(ld as LoadMoment).dir ?? "ccw"}
                        onChange={(e) =>
                          updateLoad(idx, {
                            ...(ld as LoadMoment),
                            dir: e.target.value as "ccw" | "cw",
                          })
                        }
                        className="mt-1 w-full rounded-xl border border-gray-300 px-3 py-2"
                      >
                        <option value="ccw">
                          Counter-clockwise (negative)
                        </option>
                        <option value="cw">Clockwise (positive)</option>
                      </select>
                    </label>
                  </>
                )}

                {/* Action column */}
                <div className="order-last md:order-none md:col-span-2 md:col-start-13 flex items-center justify-center space-x-2">
                  <button
                    onClick={() => removeLoad(idx)}
                    className="rounded-md px-4 py-2 border hover:bg-gray-100 bg-white text-sm"
                    aria-label={`Remove load ${idx + 1}`}
                    title="Remove this load"
                  >
                    Remove
                  </button>
                </div>
              </div>
            ))}
            <div className="flex gap-2">
              <button
                onClick={() => addPointLoad()}
                className="rounded-md px-3 py-1 border"
              >
                + Add point
              </button>
              <button
                onClick={() => addUDL()}
                className="rounded-md px-3 py-1 border"
              >
                + Add UDL
              </button>
              <button
                onClick={() => addMoment()}
                className="rounded-md px-3 py-1 border"
              >
                + Add moment
              </button>
            </div>
          </div>
        </div>

        {error && (
          <div className="bg-red-50 border border-red-200 text-red-700 p-2 rounded">
            {error}
          </div>
        )}

        {out && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {/* Summary */}
            <div className="bg-white p-4 rounded-2xl shadow space-y-1">
              <h2 className="font-semibold">Reactions</h2>
              {out.support === "ss" ? (
                <>
                  <p>
                    <strong>Rₐ</strong> = {format(out.RA!)}{" "}
                    {problem.units.force}
                  </p>
                  <p>
                    <strong>Rᴯ</strong> = {format(out.RB!)}{" "}
                    {problem.units.force}
                  </p>
                </>
              ) : out.support === "overhang_right" ? (
                <>
                  <p>
                    <strong>Rₐ</strong> = {format(out.RA!)}{" "}
                    {problem.units.force}
                  </p>
                  <p>
                    <strong>R_b (at x=b)</strong> = {format(out.RB!)}{" "}
                    {problem.units.force}
                  </p>
                </>
              ) : out.support === "overhang_left" ? (
                <>
                  <p>
                    <strong>R_a (at x=a)</strong> = {format(out.RA!)}{" "}
                    {problem.units.force}
                  </p>
                  <p>
                    <strong>Rᴯ (at x=L)</strong> = {format(out.RB!)}{" "}
                    {problem.units.force}
                  </p>
                </>
              ) : out.support === "overhang_both" ? (
                <>
                  <p>
                    <strong>R_a (at x=a)</strong> = {format(out.RA!)}{" "}
                    {problem.units.force}
                  </p>
                  <p>
                    <strong>R_b (at x=b)</strong> = {format(out.RB!)}{" "}
                    {problem.units.force}
                  </p>
                </>
              ) : out.support === "propped_left" ? (
                <>
                  <p>
                    <strong>Support @ x=L</strong> = {format(out.RB ?? 0)}{" "}
                    {problem.units.force}
                  </p>
                  <p>
                    <strong>
                      Fixed-end reaction R<sub>fixed</sub>
                    </strong>{" "}
                    = {format(out.Rfix ?? 0)} {problem.units.force}
                  </p>
                  <p>
                    <strong>
                      Fixed-end moment M<sub>fixed</sub>
                    </strong>{" "}
                    = {format(out.Mfix ?? 0)} {problem.units.moment}
                  </p>
                </>
              ) : (
                // cantilever_left / cantilever_right
                <>
                  <p>
                    <strong>R<sub>fixed</sub></strong> ={" "}
                    {format(out.Rfix!)} {problem.units.force}
                  </p>
                  <p>
                    <strong>M<sub>fixed</sub></strong> ={" "}
                    {format(out.Mfix!)} {problem.units.moment}
                  </p>
                </>
              )}
              <h3 className="font-semibold pt-2">Max |M|</h3>
              <p>
                At x = {format(out.Mmax.x)} {problem.units.length}, |M|
                max = {format(Math.abs(out.Mmax.M))}{" "}
                {problem.units.moment}
              </p>
              <div className="pt-2 space-x-2">
                <button
                  onClick={() => setShowSFD(true)}
                  className="rounded-md px-3 py-1 border hover:bg-gray-50"
                >
                  Open SFD preview
                </button>
                <button
                  onClick={() => setShowBMD(true)}
                  className="rounded-md px-3 py-1 border hover:bg-gray-50"
                >
                  Open BMD preview
                </button>
              </div>
              <div className="text-xs text-gray-500 pt-2">
                dV/dx = −w(x); dM/dx = V(x). Point loads cause jumps in V
                by P. Point moments cause jumps in M by their signed value.
                <div className="pt-1">
                  Note: point moments use the convention{" "}
                  <strong>CCW = negative</strong>,{" "}
                  <strong>CW = positive</strong>.
                </div>
              </div>
            </div>

            {/* SFD */}
            <div className="bg-white p-4 rounded-2xl shadow">
              <h2 className="font-semibold mb-2">
                Shear Force Diagram (SFD)
              </h2>
              <svg viewBox={`0 0 ${width} ${height}`} className="w-full">
                <path
                  d={`M${xScale(0)},${yScaleV(0)} L${xScale(
                    problem.L
                  )},${yScaleV(0)}`}
                  stroke="currentColor"
                />
                <path
                  d={pathFrom(
                    out.pointsV.map((p) => ({ x: p.x, y: p.V })),
                    xScale,
                    yScaleV
                  )}
                  stroke="currentColor"
                  strokeWidth={2}
                  fill="none"
                />
                {out.jumps.map((j, i) => (
                  <line
                    key={i}
                    x1={xScale(j.x)}
                    y1={yScaleV(j.Vbefore)}
                    x2={xScale(j.x)}
                    y2={yScaleV(j.Vafter)}
                    stroke="currentColor"
                    strokeDasharray="4 4"
                  />
                ))}
                {/* support glyphs */}
                {problem.support === "ss" ? (
                  <>
                    <SupportPin x={xScale(0)} y={height - 8} />
                    <SupportPin
                      x={xScale(problem.L)}
                      y={height - 8}
                    />
                  </>
                ) : problem.support === "cantilever_left" ? (
                  <SupportFixedLeft
                    x={xScale(0)}
                    y={height - 8}
                  />
                ) : problem.support === "cantilever_right" ? (
                  <SupportFixedRight
                    x={xScale(problem.L)}
                    y={height - 8}
                  />
                ) : problem.support === "propped_left" ? (
                  <>
                    <SupportFixedLeft
                      x={xScale(0)}
                      y={height - 8}
                    />
                    <SupportPin x={xScale(problem.L)} y={height - 8} />
                  </>
                ) : problem.support === "overhang_right" ? (
                  <>
                    <SupportPin x={xScale(0)} y={height - 8} />
                    <SupportPin
                      x={xScale(problem.b ?? 0)}
                      y={height - 8}
                    />
                  </>
                ) : problem.support === "overhang_left" ? (
                  <>
                    <SupportPin
                      x={xScale(problem.a ?? 0)}
                      y={height - 8}
                    />
                    <SupportPin
                      x={xScale(problem.L)}
                      y={height - 8}
                    />
                  </>
                ) : (
                  // overhang_both
                  <>
                    <SupportPin
                      x={xScale(problem.a ?? 0)}
                      y={height - 8}
                    />
                    <SupportPin
                      x={xScale(problem.b ?? 0)}
                      y={height - 8}
                    />
                  </>
                )}
                {/* loads visuals */}
                {problem.loads.map((ld, i) =>
                  ld.kind === "point" ? (
                    <LoadArrow
                      key={`p${i}`}
                      x={xScale(ld.x)}
                      y={24}
                      label={`P=${format(ld.P)} ${
                        problem.units.force
                      }`}
                    />
                  ) : ld.kind === "udl" ? (
                    <UDLArrows
                      key={`u${i}`}
                      a={xScale(ld.a)}
                      b={xScale(ld.b)}
                      y={24}
                      label={`w=${format(ld.w)} ${
                        problem.units.force
                      }/${problem.units.length}`}
                    />
                  ) : (
                    <MomentGlyph
                      key={`m${i}`}
                      x={xScale(ld.x)}
                      signed={signedMomentOf(ld)}
                      label={`M=${format(
                        signedMomentOf(ld)
                      )} ${problem.units.moment}`}
                    />
                  )
                )}
                <XAxisTicks
                  L={problem.L}
                  xScale={xScale}
                  y={height - 16}
                  units={problem.units.length}
                />
              </svg>
              <div className="pt-2 text-right">
                <button
                  onClick={() => setShowSFD(true)}
                  className="text-sm underline"
                >
                  Preview
                </button>
              </div>
            </div>

            {/* BMD */}
            <div className="bg-white p-4 rounded-2xl shadow">
              <h2 className="font-semibold mb-2">
                Bending Moment Diagram (BMD)
              </h2>
              <svg viewBox={`0 0 ${width} ${height}`} className="w-full">
                <path
                  d={`M${xScale(0)},${yScaleM(0)} L${xScale(
                    problem.L
                  )},${yScaleM(0)}`}
                  stroke="currentColor"
                />
                <path
                  d={pathFrom(
                    out.pointsM.map((p) => ({ x: p.x, y: p.M })),
                    xScale,
                    yScaleM
                  )}
                  stroke="currentColor"
                  strokeWidth={2}
                  fill="none"
                />
                <circle
                  cx={xScale(out.Mmax.x)}
                  cy={yScaleM(out.Mmax.M)}
                  r={3}
                  fill="currentColor"
                />
                <text
                  x={xScale(out.Mmax.x) + 6}
                  y={yScaleM(out.Mmax.M) - 6}
                  fontSize={12}
                >
                  |M|max at x = {format(out.Mmax.x)}{" "}
                  {problem.units.length}
                </text>
                {problem.support === "ss" ? (
                  <>
                    <SupportPin x={xScale(0)} y={height - 8} />
                    <SupportPin
                      x={xScale(problem.L)}
                      y={height - 8}
                    />
                  </>
                ) : problem.support === "cantilever_left" ? (
                  <SupportFixedLeft
                    x={xScale(0)}
                    y={height - 8}
                  />
                ) : problem.support === "cantilever_right" ? (
                  <SupportFixedRight
                    x={xScale(problem.L)}
                    y={height - 8}
                  />
                ) : problem.support === "propped_left" ? (
                  <>
                    <SupportFixedLeft
                      x={xScale(0)}
                      y={height - 8}
                    />
                    <SupportPin x={xScale(problem.L)} y={height - 8} />
                  </>
                ) : problem.support === "overhang_right" ? (
                  <>
                    <SupportPin x={xScale(0)} y={height - 8} />
                    <SupportPin
                      x={xScale(problem.b ?? 0)}
                      y={height - 8}
                    />
                  </>
                ) : problem.support === "overhang_left" ? (
                  <>
                    <SupportPin
                      x={xScale(problem.a ?? 0)}
                      y={height - 8}
                    />
                    <SupportPin
                      x={xScale(problem.L)}
                      y={height - 8}
                    />
                  </>
                ) : (
                  // overhang_both
                  <>
                    <SupportPin
                      x={xScale(problem.a ?? 0)}
                      y={height - 8}
                    />
                    <SupportPin
                      x={xScale(problem.b ?? 0)}
                      y={height - 8}
                    />
                  </>
                )}
                {problem.loads.map((ld, i) =>
                  ld.kind === "point" ? (
                    <LoadArrow
                      key={`p2${i}`}
                      x={xScale(ld.x)}
                      y={24}
                    />
                  ) : ld.kind === "udl" ? (
                    <UDLArrows
                      key={`u2${i}`}
                      a={xScale(ld.a)}
                      b={xScale(ld.b)}
                      y={24}
                    />
                  ) : (
                    <MomentGlyph
                      key={`mm2${i}`}
                      x={xScale(ld.x)}
                      signed={signedMomentOf(ld)}
                    />
                  )
                )}
                <XAxisTicks
                  L={problem.L}
                  xScale={xScale}
                  y={height - 16}
                  units={problem.units.length}
                />
              </svg>
              <div className="pt-2 text-right">
                <button
                  onClick={() => setShowBMD(true)}
                  className="text-sm underline"
                >
                  Preview
                </button>
              </div>
            </div>
          </div>
        )}

        {/* PREVIEW MODALS */}
        {out && showSFD && (
          <PreviewModal
            title="SFD Preview (zoom & pan)"
            onClose={() => setShowSFD(false)}
          >
            <ZoomSVG viewBox={`0 0 ${width} ${height}`} height={560}>
              <>
                <path
                  d={`M${xScale(0)},${yScaleV(0)} L${xScale(
                    problem.L
                  )},${yScaleV(0)}`}
                  stroke="black"
                />
                <path
                  d={pathFrom(
                    out.pointsV.map((p) => ({ x: p.x, y: p.V })),
                    xScale,
                    yScaleV
                  )}
                  stroke="black"
                  strokeWidth={2}
                  fill="none"
                />
                {out.jumps.map((j, i) => (
                  <line
                    key={i}
                    x1={xScale(j.x)}
                    y1={yScaleV(j.Vbefore)}
                    x2={xScale(j.x)}
                    y2={yScaleV(j.Vafter)}
                    stroke="black"
                    strokeDasharray="4 4"
                  />
                ))}
                {problem.support === "ss" ? (
                  <>
                    <SupportPin x={xScale(0)} y={height - 8} />
                    <SupportPin
                      x={xScale(problem.L)}
                      y={height - 8}
                    />
                  </>
                ) : problem.support === "cantilever_left" ? (
                  <SupportFixedLeft
                    x={xScale(0)}
                    y={height - 8}
                  />
                ) : problem.support === "cantilever_right" ? (
                  <SupportFixedRight
                    x={xScale(problem.L)}
                    y={height - 8}
                  />
                ) : problem.support === "propped_left" ? (
                  <>
                    <SupportFixedLeft
                      x={xScale(0)}
                      y={height - 8}
                    />
                    <SupportPin x={xScale(problem.L)} y={height - 8} />
                  </>
                ) : problem.support === "overhang_right" ? (
                  <>
                    <SupportPin x={xScale(0)} y={height - 8} />
                    <SupportPin
                      x={xScale(problem.b ?? 0)}
                      y={height - 8}
                    />
                  </>
                ) : problem.support === "overhang_left" ? (
                  <>
                    <SupportPin
                      x={xScale(problem.a ?? 0)}
                      y={height - 8}
                    />
                    <SupportPin
                      x={xScale(problem.L)}
                      y={height - 8}
                    />
                  </>
                ) : (
                  // overhang_both
                  <>
                    <SupportPin
                      x={xScale(problem.a ?? 0)}
                      y={height - 8}
                    />
                    <SupportPin
                      x={xScale(problem.b ?? 0)}
                      y={height - 8}
                    />
                  </>
                )}
                {problem.loads.map((ld, i) =>
                  ld.kind === "point" ? (
                    <LoadArrow
                      key={`pp${i}`}
                      x={xScale(ld.x)}
                      y={24}
                      label={`P=${format(ld.P)} ${
                        problem.units.force
                      }`}
                    />
                  ) : ld.kind === "udl" ? (
                    <UDLArrows
                      key={`uu${i}`}
                      a={xScale(ld.a)}
                      b={xScale(ld.b)}
                      y={24}
                      label={`w=${format(ld.w)} ${
                        problem.units.force
                      }/${problem.units.length}`}
                    />
                  ) : (
                    <MomentGlyph
                      key={`mm${i}`}
                      x={xScale(ld.x)}
                      signed={signedMomentOf(ld)}
                      label={`M=${format(
                        signedMomentOf(ld)
                      )} ${problem.units.moment}`}
                    />
                  )
                )}
                <XAxisTicks
                  L={problem.L}
                  xScale={xScale}
                  y={height - 16}
                  units={problem.units.length}
                />
              </>
            </ZoomSVG>
          </PreviewModal>
        )}

        {out && showBMD && (
          <PreviewModal
            title="BMD Preview (zoom & pan)"
            onClose={() => setShowBMD(false)}
          >
            <ZoomSVG viewBox={`0 0 ${width} ${height}`} height={560}>
              <>
                <path
                  d={`M${xScale(0)},${yScaleM(0)} L${xScale(
                    problem.L
                  )},${yScaleM(0)}`}
                  stroke="black"
                />
                <path
                  d={pathFrom(
                    out.pointsM.map((p) => ({ x: p.x, y: p.M })),
                    xScale,
                    yScaleM
                  )}
                  stroke="black"
                  strokeWidth={2}
                  fill="none"
                />
                <circle
                  cx={xScale(out.Mmax.x)}
                  cy={yScaleM(out.Mmax.M)}
                  r={3}
                  fill="black"
                />
                <text
                  x={xScale(out.Mmax.x) + 6}
                  y={yScaleM(out.Mmax.M) - 6}
                  fontSize={12}
                >
                  |M|max at x = {format(out.Mmax.x)}{" "}
                  {problem.units.length}
                </text>
                {problem.support === "ss" ? (
                  <>
                    <SupportPin x={xScale(0)} y={height - 8} />
                    <SupportPin
                      x={xScale(problem.L)}
                      y={height - 8}
                    />
                  </>
                ) : problem.support === "cantilever_left" ? (
                  <SupportFixedLeft
                    x={xScale(0)}
                    y={height - 8}
                  />
                ) : problem.support === "cantilever_right" ? (
                  <SupportFixedRight
                    x={xScale(problem.L)}
                    y={height - 8}
                  />
                ) : problem.support === "propped_left" ? (
                  <>
                    <SupportFixedLeft
                      x={xScale(0)}
                      y={height - 8}
                    />
                    <SupportPin x={xScale(problem.L)} y={height - 8} />
                  </>
                ) : problem.support === "overhang_right" ? (
                  <>
                    <SupportPin x={xScale(0)} y={height - 8} />
                    <SupportPin
                      x={xScale(problem.b ?? 0)}
                      y={height - 8}
                    />
                  </>
                ) : problem.support === "overhang_left" ? (
                  <>
                    <SupportPin
                      x={xScale(problem.a ?? 0)}
                      y={height - 8}
                    />
                    <SupportPin
                      x={xScale(problem.L)}
                      y={height - 8}
                    />
                  </>
                ) : (
                  // overhang_both
                  <>
                    <SupportPin
                      x={xScale(problem.a ?? 0)}
                      y={height - 8}
                    />
                    <SupportPin
                      x={xScale(problem.b ?? 0)}
                      y={height - 8}
                    />
                  </>
                )}
                {problem.loads.map((ld, i) =>
                  ld.kind === "point" ? (
                    <LoadArrow
                      key={`pp2${i}`}
                      x={xScale(ld.x)}
                      y={24}
                    />
                  ) : ld.kind === "udl" ? (
                    <UDLArrows
                      key={`uu2${i}`}
                      a={xScale(ld.a)}
                      b={xScale(ld.b)}
                      y={24}
                    />
                  ) : (
                    <MomentGlyph
                      key={`mm2${i}`}
                      x={xScale(ld.x)}
                      signed={signedMomentOf(ld)}
                    />
                  )
                )}
                <XAxisTicks
                  L={problem.L}
                  xScale={xScale}
                  y={height - 16}
                  units={problem.units.length}
                />
              </>
            </ZoomSVG>
          </PreviewModal>
        )}
      </div>
    </div>
  );

  // ---- local helpers to modify loads ----
  function updateLoad(i: number, next: Load) {
    setProblem((s) => ({
      ...s,
      loads: s.loads.map((ld, idx) => (idx === i ? next : ld)),
    }));
  }
  function removeLoad(i: number) {
    setProblem((s) => ({
      ...s,
      loads: s.loads.filter((_, idx) => idx !== i),
    }));
  }
  function addPointLoad() {
    setProblem((s) => ({
      ...s,
      loads: [
        ...s.loads,
        {
          kind: "point",
          P: 5,
          x: Math.min(s.L, Math.max(0, s.L / 2)),
        },
      ],
    }));
  }
  function addUDL() {
    setProblem((s) => ({
      ...s,
      loads: [
        ...s.loads,
        {
          kind: "udl",
          w: 2,
          a: Math.max(0, s.L * 0.2),
          b: Math.max(0, s.L * 0.8),
        },
      ],
    }));
  }
  function addMoment() {
    setProblem((s) => ({
      ...s,
      loads: [
        ...s.loads,
        {
          kind: "moment",
          M: 5,
          x: Math.min(s.L, Math.max(0, s.L / 2)),
          dir: "ccw",
        },
      ],
    }));
  }
}

// ---------- Simple input field ----------
function Field({
  label,
  value,
  onChange,
  min,
  max,
  step = 0.1,
  className = "",
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
  className?: string;
}) {
  return (
    <label className={`block ${className}`}>
      <span className="text-sm text-gray-700">{label}</span>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="mt-1 w-full rounded-xl border border-gray-300 px-3 py-2 focus:outline-none focus:ring-2 focus:ring-gray-900"
      />
    </label>
  );
}
