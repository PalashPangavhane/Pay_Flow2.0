/**
 * GlobalGraph — the full-network "sphere" view Swayam asked for. Unlike the
 * per-account k-hop subgraph (one focal account), this spans the whole
 * transaction network so the global topology (mule rings, layering chains,
 * dense clusters) is visible at once. Has a node-count control so the pitcher
 * can scale it for a smooth vs dense render.
 */

import { useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Api } from "../lib/api";
import { Panel, State } from "./Primitives";
import ForceGraph2D, { type ForceGraphMethods } from "react-force-graph-2d";
import { useThemeStore } from "../store/theme";

export function GlobalGraph() {
  const [n, setN] = useState(300);
  const isDark = useThemeStore((s) => s.mode) === "dark";
  const fgRef = useRef<ForceGraphMethods | undefined>(undefined);

  const { data, isLoading } = useQuery({
    queryKey: ["global-graph", n],
    queryFn: () => Api.globalGraph(n),
  });

  if (isLoading) return <State status="loading">Building the global network…</State>;

  const graphData = data && data.nodes.length > 0 ? {
    nodes: data.nodes.map((nd) => ({
      id: String(nd.id),
      inflow: nd.inflow ?? 0,
      outflow: nd.outflow ?? 0,
      is_fraud_node: !!nd.is_fraud,
      color: nd.is_fraud ? "#ef4444" : "#38bdf8",
      r: nd.is_fraud ? 5 : 3,
    })),
    links: [
      ...(data.links.filter((l) => !l.is_fraud).map((l) => ({
        source: String(l.source), target: String(l.target), is_fraud: false,
      }))),
      ...(data.links.filter((l) => l.is_fraud).map((l) => ({
        source: String(l.source), target: String(l.target), is_fraud: true,
      }))),
    ],
  } : null;

  return (
    <Panel
      title="Global transaction network"
      subtitle="The whole fund-flow graph at once — mule rings and layering chains form visible clusters. Drag to explore; fraud accounts glow red."
      right={
        <label className="flex items-center gap-2 text-[11px] text-muted">
          nodes
          <input
            type="range" min={80} max={800} step={40} value={n}
            onChange={(e) => setN(parseInt(e.target.value, 10))}
            className="accent-accent"
          />
          <span className="font-mono w-8 text-right text-text">{n}</span>
        </label>
      }
      pad={false}
    >
      <div className="h-[440px] w-full p-2">
        {graphData ? (
          <ForceGraph2D
            ref={fgRef as any}
            graphData={graphData}
            height={440}
            backgroundColor={isDark ? "#0a0b0f" : "#f4f6fb"}
            nodeRelSize={1}
            nodeCanvasObject={(node: any, ctx: any) => {
              const r = node.r ?? 3;
              ctx.beginPath();
              ctx.arc(node.x, node.y, r, 0, 2 * Math.PI);
              ctx.fillStyle = node.color;
              ctx.fill();
              if (node.is_fraud_node) {
                ctx.shadowColor = "#ef4444";
                ctx.shadowBlur = 8;
                ctx.fill();
                ctx.shadowBlur = 0;
              }
            }}
            nodeCanvasObjectMode={() => "replace"}
            linkColor={(l: any) => (l.is_fraud ? "#ef4444" : isDark ? "#2a3550" : "#c8d2e6")}
            linkWidth={(l: any) => (l.is_fraud ? 1.5 : 0.4)}
            cooldownTicks={200}
            enableNodeDrag
          />
        ) : (
          <p className="p-4 text-xs text-muted">No data loaded.</p>
        )}
      </div>
      {data && (
        <div className="flex gap-4 px-4 pb-3 text-[10px] text-muted">
          <span><b className="text-text">{data.nodes.length}</b> accounts</span>
          <span><b className="text-text">{data.links.length}</b> transactions</span>
          {data.n_flagged_seeds != null && (
            <span><b className="text-risk-high">{data.n_flagged_seeds}</b> flagged seeds</span>
          )}
        </div>
      )}
    </Panel>
  );
}
