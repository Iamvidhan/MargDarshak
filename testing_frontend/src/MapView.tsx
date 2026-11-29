import { useEffect, useMemo, useRef, useState } from 'react';
import type { PointerEvent } from 'react';
import type { Building, Floor, NavNode, ObjectDetection, Point, Route } from './contracts';

export const stages = ['Original', 'Preprocessed', 'Walls', 'Walkable', 'OCR', 'Openings', 'Objects', 'Semantics', 'Graph', 'Validation'] as const;
export type Stage = typeof stages[number];
export type Layers = { walls: boolean; labels: boolean; nodes: boolean; edges: boolean };
type Props = { building: Building; floor: Floor; stage: Stage; layers: Layers; selected: NavNode | null;
  onSelect: (node: NavNode) => void; route: Route | null; disconnected: string[]; component?: string[]; objects: ObjectDetection[]; marksPicked: Point[]; onMark?: (point: Point) => void };

function usePlanImage(url: string) {
  const [loaded, setLoaded] = useState<{ url: string; image?: HTMLImageElement }>();
  useEffect(() => {
    const image = new Image();
    image.onload = () => setLoaded({ url, image });
    image.onerror = () => setLoaded({ url });
    image.src = url;
    return () => { image.onload = image.onerror = null; };
  }, [url]);
  return loaded?.url === url ? loaded : undefined;
}

export default function MapView({ building, floor, stage, layers, selected, onSelect, route, disconnected, component, objects, marksPicked, onMark }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const [view, setView] = useState({ x: 0, y: 0, zoom: 1 });
  const [size, setSize] = useState({ width: 720, height: 420 });
  const base = `/api/testing/buildings/${building.building_id}/images/${encodeURIComponent(floor.floor_id)}`;
  const image = usePlanImage(`${base}/${stage === 'Preprocessed' ? 'ocr' : stage === 'Walkable' ? 'free' : 'original'}`);
  const provisional = building.extraction_warnings.some(w => w.floor_id === floor.floor_id && w.code === 'PROVISIONAL_GEOMETRY');
  const marks = useMemo(() => {
    const members = component && new Set(component);
    const nodes = building.navigation_nodes.filter(n => n.floor_id === floor.floor_id && (!members || members.has(n.node_id)));
    const index = new Map(nodes.map(n => [n.node_id, n]));
    const edges = building.navigation_edges.filter(e => e.floor_id === floor.floor_id);
    return { nodes, index, edges, disconnected: new Set(disconnected) };
  }, [building, floor, disconnected, component]);
  const scale = Math.min(size.width / floor.width, size.height / floor.height) * 0.83 * view.zoom;
  const x0 = (size.width - floor.width * scale) / 2 + view.x;
  const y0 = (size.height - floor.height * scale) / 2 + view.y;

  useEffect(() => {
    const element = canvas.current;
    if (!element || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(([entry]) => {
      setSize({ width: entry.contentRect.width, height: entry.contentRect.height });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const el = canvas.current;
    const ctx = el?.getContext('2d');
    if (!el || !ctx) return;
    const ratio = window.devicePixelRatio || 1;
    el.width = Math.max(1, Math.round(size.width * ratio));
    el.height = Math.max(1, Math.round(size.height * ratio));
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, size.width, size.height);
    ctx.translate(x0, y0);
    ctx.scale(scale, scale);
    ctx.fillStyle = '#edf0ea';
    ctx.fillRect(0, 0, floor.width, floor.height);
    if (image?.image) ctx.drawImage(image.image, 0, 0, floor.width, floor.height);
    const graph = stage === 'Graph' || stage === 'Validation';
    const layersVisible = !['Original', 'Preprocessed', 'Walkable'].includes(stage);
    const spans = floor as Floor & { wall_spans: [number, number, number][]; blocked_spans: [number, number, number][] };
    if (stage === 'Walls' || (layersVisible && layers.walls)) {
      for (const [values, color] of [[spans.wall_spans, '#ea4c63bb'], [spans.blocked_spans, '#ae45bfcc']] as const) {
        ctx.fillStyle = color;
        for (const [y, x, end] of values ?? []) ctx.fillRect(x, y, end - x, 1);
      }
    }
    const polygon = (points: Point[], closed = false) => {
      if (!points.length) return;
      ctx.beginPath();
      ctx.moveTo(...points[0]);
      for (const point of points.slice(1)) ctx.lineTo(...point);
      if (closed) ctx.closePath();
    };

    if (stage === 'Semantics') {
      for (const region of building.regions.filter(r => r.floor_id === floor.floor_id)) {
        polygon(region.polygon, true);
        ctx.fillStyle = region.type === 'corridor' ? '#13aa8b66' : region.type === 'unknown' || provisional ? '#e8a34366' : '#6f76ce55';
        ctx.strokeStyle = '#343c70';
        ctx.lineWidth = 1 / scale;
        ctx.fill(); ctx.stroke();
      }
    }
    if (graph && layers.edges) {
      ctx.beginPath();
      for (const edge of marks.edges) {
        const a = marks.index.get(edge.source), b = marks.index.get(edge.target);
        if (!a || !b || (a.x === b.x && a.y === b.y)) continue;
        ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
        if (scale < 1) continue;
        const angle = Math.atan2(b.y - a.y, b.x - a.x);
        const x = a.x + (b.x - a.x) * .68, y = a.y + (b.y - a.y) * .68;
        const length = 2.1 / scale;
        ctx.moveTo(x - length * Math.cos(angle - .6), y - length * Math.sin(angle - .6));
        ctx.lineTo(x, y);
        ctx.lineTo(x - length * Math.cos(angle + .6), y - length * Math.sin(angle + .6));
      }
      ctx.lineWidth = .65 / scale; ctx.strokeStyle = '#236e6658'; ctx.stroke();
    }
    if (['Openings', 'Semantics', 'Graph', 'Validation'].includes(stage)) {
      for (const portal of building.portals.filter(p => p.floor_id === floor.floor_id)) {
        const active = portal.review_status !== 'candidate' && portal.type !== 'unknown' && portal.traversal.available;
        polygon(portal.segment);
        ctx.setLineDash(active ? [] : [4 / scale, 3 / scale]);
        ctx.strokeStyle = active ? '#057f69' : '#d27b05';
        ctx.lineWidth = 3 / scale; ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    if (stage === 'OCR' || (layersVisible && layers.labels)) {
      ctx.font = `600 ${10 / scale}px system-ui`;
      for (const observation of floor.label_observations) {
        const { text, box: [x, y, w, h] } = observation.detection;
        ctx.strokeStyle = observation.status === 'contained' || observation.status === 'reviewed' ? '#204470' : '#ae6005';
        ctx.lineWidth = 1 / scale;
        if (stage === 'OCR') ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = '#f7fbfd';
        const label = stage === 'OCR' ? `${text} · ${Math.round(observation.detection.confidence * 100)}%` : text;
        ctx.fillRect(x - 2 / scale, y - 13 / scale, ctx.measureText(label).width + 4 / scale, 12 / scale);
        ctx.fillStyle = ctx.strokeStyle; ctx.fillText(label, x, y - 3 / scale);
      }
    }
    for (const [color, orphan] of [['#08685e', false], ['#c33f35', true]] as const) {
      if (!graph || !layers.nodes) break;
      ctx.beginPath();
      for (const node of marks.nodes) {
        if (marks.disconnected.has(node.node_id) !== orphan) continue;
        const radius = (orphan ? 2.1 : 1.55) / scale;
        ctx.moveTo(node.x + radius, node.y);
        ctx.arc(node.x, node.y, radius, 0, 2 * Math.PI);
      }
      ctx.fillStyle = color; ctx.fill();
    }
    if (stage === 'Objects') {
      ctx.font = `600 ${11 / scale}px system-ui`;
      ctx.lineWidth = 1.5 / scale;
      for (const object of objects) {
        const [x, y, right, bottom] = object.box;
        ctx.strokeStyle = object.label === 'door' ? '#b46406' : object.label === 'window' ? '#1773c5' : '#7840ac';
        ctx.strokeRect(x, y, right - x, bottom - y);
        const label = `${object.label} ${Math.round(object.confidence * 100)}%`;
        ctx.fillStyle = '#fff';
        ctx.fillRect(x, y - 13 / scale, ctx.measureText(label).width + 5 / scale, 12 / scale);
        ctx.fillStyle = ctx.strokeStyle; ctx.fillText(label, x + 2 / scale, y - 3 / scale);
      }
    }
    if (marksPicked.length) {
      polygon(marksPicked);
      ctx.strokeStyle = '#c037d1'; ctx.lineWidth = 3 / scale; ctx.stroke();
      for (const [x, y] of marksPicked) {
        ctx.beginPath(); ctx.arc(x, y, 5 / scale, 0, 2 * Math.PI);
        ctx.fillStyle = '#c037d1'; ctx.fill();
      }
    }
    for (const path of route?.floor_paths ?? []) {
      if (path.floor_id !== floor.floor_id) continue;
      polygon(path.points);
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 7 / scale; ctx.stroke();
      ctx.strokeStyle = '#005bfa'; ctx.lineWidth = 4 / scale; ctx.stroke();
    }
    if (selected?.floor_id === floor.floor_id) {
      ctx.beginPath(); ctx.arc(selected.x, selected.y, 6 / scale, 0, 2 * Math.PI);
      ctx.fillStyle = '#ffd578'; ctx.fill();
      ctx.strokeStyle = '#111827'; ctx.lineWidth = 2 / scale; ctx.stroke();
    }
  }, [building, disconnected, floor, image, layers, marks, marksPicked, objects, provisional, route, scale, selected, size, stage, x0, y0]);

  function move(event: PointerEvent<HTMLCanvasElement>) {
    if (!drag.current) return;
    const dx = event.clientX - drag.current.x, dy = event.clientY - drag.current.y;
    if (!drag.current.moved && Math.hypot(dx, dy) < 3) return;
    drag.current = { x: event.clientX, y: event.clientY, moved: true };
    setView(v => ({ ...v, x: v.x + dx, y: v.y + dy }));
  }
  function release(event: PointerEvent<HTMLCanvasElement>) {
    const previous = drag.current;
    drag.current = null;
    if (!previous || previous.moved) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - rect.left - x0) / scale, y = (event.clientY - rect.top - y0) / scale;
    if (onMark) {
      if (x >= 0 && x < floor.width && y >= 0 && y < floor.height) onMark([Math.floor(x), Math.floor(y)]);
      return;
    }
    let nearest: NavNode | undefined;
    let distance = 16 / scale;
    for (const node of marks.nodes) {
      const next = Math.hypot(node.x - x, node.y - y);
      if (next < distance) { nearest = node; distance = next; }
    }
    if (nearest) onSelect(nearest);
  }
  const zoom = (amount: number) => setView(v => ({ ...v, zoom: Math.max(.35, Math.min(8, v.zoom * amount)) }));

  return <div className="map-frame">
    <canvas ref={canvas} aria-label="Interactive floor plan" onWheel={e => zoom(e.deltaY < 0 ? 1.12 : .89)}
      onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); drag.current = { x: e.clientX, y: e.clientY, moved: false }; }}
      onPointerMove={move} onPointerUp={release} onPointerCancel={() => { drag.current = null; }} />
    {image && !image.image && <div className="map-error" role="alert">Diagnostic image could not be loaded.</div>}
    <div className="zoom-controls" aria-label="Map controls">
      <button aria-label="Zoom in" onClick={() => zoom(1.25)}>+</button>
      <button aria-label="Zoom out" onClick={() => zoom(.8)}>−</button>
      <button aria-label="Reset view" onClick={() => setView({ x: 0, y: 0, zoom: 1 })}>Fit</button>
    </div>
    <span className="zoom-value">{Math.round(view.zoom * 100)}%</span>
  </div>;
}
