/**
 * FundFlowGraph — interactive force-directed visualization of an account's
 * k-hop fund flow. The ARGUS "wow moment": judges see the mule ring / fan-in
 * fan-out light up, drag nodes around, and watch fraud edges glow red.
 *
 * Rendering notes (these were the source of the "graph not displaying" bug):
 *   - react-force-graph-2d's canvas needs an EXPLICIT pixel width/height, or it
 *     defaults to the window size and can render at 0 width inside a flex/grid
 *     column. We measure the parent with a ResizeObserver and pass live dims.
 *   - When nodeCanvasObject is provided it FULLY owns node drawing — nodeColor/
 *     nodeRelSize are ignored for rendering (they still feed the lib's internal
 *     bounds). So we set node.color ourselves and draw from it in one place.
 *   - d3 force strength is tuned so a 50-node subgraph settles into a readable
 *     layout without nodes flying off-screen.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph2D, { type ForceGraphMethods } from "react-force-graph-2d";
import type { Subgraph } from "../lib/types";

/** Minimal graph shape both the investigation subgraph and the KG sample satisfy.
 * (The KG sample lacks focal_account_id/total_edges, so we don't require them.) */
export interface GraphInput {
  nodes: { id: number; inflow?: number; outflow?: number; is_focal?: boolean }[];
  links: { source: number; target: number; amount?: number; channel?: string; is_fraud?: boolean }[];
  total_edges?: number;
  truncated?: boolean;
}

export function FundFlowGraph({ data }: { data: Subgraph | GraphInput }) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const fgRef = useRef<ForceGraphMethods | undefined>(undefined);
  const [size, setSize] = useState({ w: 600, h: 380 });

  // Measure the wrapper so the canvas fills it (defaults until first measure).
  useEffect(() => {
    if (!wrapRef.current) return;
    const el = wrapRef.current;
    const update = () => {
      const w = el.clientWidth || 600;
      const h = Math.max(360, Math.min(440, w * 0.55));
      setSize({ w, h });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Convert API shape -> react-force-graph shape; set node.color up front so the
  // custom canvas draw has a single source of truth. MEMOIZED so the node/link
  // object identity stays stable across parent re-renders — react-force-graph's
  // d3 simulation mutates node objects (adds x/y/vx/vy) in place, and if we hand
  // it fresh objects every render the simulation state resets and all nodes pile
  // up / freeze (this was the "no edges visible" bug).
  const graphData = useMemo(() => ({
    nodes: data.nodes.map((n) => {
      const inflow = n.inflow ?? 0;
      const outflow = n.outflow ?? 0;
      const vol = inflow + outflow;
      const color = n.is_focal ? "#6366f1" : vol > 0 ? "#38bdf8" : "#8b93a7";
      const r = n.is_focal ? 9 : Math.min(7, 2 + Math.log10(vol + 1));
      return { id: String(n.id), inflow, outflow, is_focal: !!n.is_focal, color, r };
    }),
    // Reorder links so FRAUD edges draw LAST (on top) — force-graph paints in
    // array order, so otherwise the fraud edges get buried under the legit ones.
    links: [
      ...data.links.filter((l) => !l.is_fraud).map((l) => ({
        source: String(l.source), target: String(l.target),
        amount: l.amount, channel: l.channel, is_fraud: false,
      })),
      ...data.links.filter((l) => l.is_fraud).map((l) => ({
        source: String(l.source), target: String(l.target),
        amount: l.amount, channel: l.channel, is_fraud: true,
      })),
    ],
  }), [data]);

  // Settle the simulation for a clean layout. Reheats when data changes.
  useEffect(() => {
    const fg = fgRef.current;
    if (!fg) return;
    fg.d3Force("charge")?.strength(-120);
    fg.d3Force("link")?.distance(60);
    fg.d3ReheatSimulation();
  }, [graphData]);

  return (
    <div ref={wrapRef} className="w-full rounded-lg border border-border bg-ink">
      {graphData.nodes.length === 0 ? (
        <div className="flex h-40 items-center justify-center text-sm text-muted">
          No fund-flow edges for this account.
        </div>
      ) : (
        <ForceGraph2D
          ref={fgRef as any}
          graphData={graphData}
          width={size.w}
          height={size.h}
          backgroundColor="#0a0b0f"
          nodeId="id"
          nodeRelSize={1}
          nodeCanvasObject={(node: any, ctx: any, globalScale: number) => {
            const r = (node.r ?? 5) as number;
            ctx.beginPath();
            ctx.arc(node.x, node.y, r, 0, 2 * Math.PI);
            ctx.fillStyle = node.color;
            ctx.fill();
            if (node.is_focal) {
              ctx.strokeStyle = "#818cf8";
              ctx.lineWidth = 2;
              ctx.stroke();
            }
            // Label focal node + significant hubs once zoomed in a bit.
            if ((node.is_focal || r >= 5) && globalScale > 1.1) {
              ctx.font = `${10 / globalScale}px Inter, sans-serif`;
              ctx.fillStyle = "#e6e8ee";
              ctx.textAlign = "center";
              ctx.fillText(String(node.id), node.x, node.y + r + 9 / globalScale);
            }
          }}
          nodeCanvasObjectMode={() => "replace"}
          nodeLabel={(n: any) =>
            `Account ${n.id}${n.is_focal ? " (focal)" : ""}\nin: ₹${(n.inflow ?? 0).toLocaleString("en-IN")}\nout: ₹${(n.outflow ?? 0).toLocaleString("en-IN")}`
          }
          linkColor={(l: any) => (l.is_fraud ? "#ef4444" : "#33405a")}
          linkWidth={(l: any) => (l.is_fraud ? 3.2 : 0.8)}
          linkLineDash={(l: any) => (l.is_fraud ? [4, 3] : null)}
          linkDirectionalArrowLength={(l: any) => (l.is_fraud ? 5 : 3)}
          linkDirectionalArrowRelPos={1}
          linkDirectionalArrowColor={(l: any) => (l.is_fraud ? "#ef4444" : "#33405a")}
          linkLabel={(l: any) =>
            `₹${(l.amount ?? 0).toLocaleString("en-IN")} · ${l.channel ?? ""}${l.is_fraud ? " · ⚠ FLAGGED FRAUD" : ""}`
          }
          cooldownTicks={150}
          enableNodeDrag
        />
      )}
      {data.truncated && (
        <p className="px-3 pb-2 text-[10px] text-muted">
          Showing {data.links.length} of {data.total_edges} edges (truncated for clarity).
        </p>
      )}
      <div className="flex gap-4 px-3 pb-2 text-[10px] text-muted">
        <span className="flex items-center gap-1"><span className="inline-block h-2 w-2 rounded-full" style={{ background: "#6366f1" }} /> focal account</span>
        <span className="flex items-center gap-1"><span className="inline-block h-2 w-2 rounded-full" style={{ background: "#38bdf8" }} /> connected</span>
        <span className="flex items-center gap-1"><span className="inline-block h-3 w-3" style={{ background: "#ef4444" }} /> fraud edge</span>
      </div>
    </div>
  );
}
