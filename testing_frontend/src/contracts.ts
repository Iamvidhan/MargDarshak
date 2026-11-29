export type Point = [number, number];
export type NavNode = { node_id: string; floor_id: string; x: number; y: number; type: string; region_id: string; source: string };
export type Edge = { source: string; target: string; floor_id: string | null; type: string; cost: number; accessible: boolean | null };
export type Floor = { floor_id: string; level: number; name: string; width: number; height: number; metres_per_pixel: number | null; extraction_status: string;
  label_observations: { status: string; region_id?: string | null; anchor_node_id?: string | null; detection: { text: string; confidence: number; box: [number, number, number, number] } }[] };
export type Region = { region_id: string; floor_id: string; type: string; polygon: Point[]; label: string | null; aliases: string[]; access_node_id: string | null };
export type Portal = { portal_id: string; floor_id: string; type: string; review_status: string; confidence?: number | null; traversal: { available: boolean }; segment: [Point, Point] };
export type Building = { building_id: string; name: string; schema_version: string; floors: Floor[]; regions: Region[]; portals: Portal[];
  navigation_nodes: NavNode[]; navigation_edges: Edge[]; extraction_warnings: { code: string; message: string; severity: string; floor_id?: string | null }[] };
export type Route = { cost: number; cost_unit: string; assurance: string; floor_paths: { floor_id: string; points: Point[] }[];
  floor_transitions: { connection_id: string; type: string; from_floor_id: string; to_floor_id: string }[];
  steps: { action: string; instruction: string; floor_id: string; distance: number | null; distance_unit: 'm' | 'px' | null }[] };
export type ApiError = { code: string; message: string; issues?: string[] };
export type RoutingRequest = { start: string; destination: string; preferences: { avoid_stairs?: boolean; wheelchair_accessible: boolean } };
export type Scenario = { id: string; name: string };
export type Job = { status: 'queued' | 'running' | 'ready' | 'failed'; stage: string; history: string[]; building_id?: string;
  validation?: unknown; components?: Record<string, string[][]>; wall_counts?: Record<string, number>; disconnected?: Record<string, string[]>; elapsed_ms?: number; error?: ApiError;
  scenario?: { passed: boolean; observed: string; elapsed_ms?: number; route?: Route; request?: RoutingRequest; error?: ApiError } };
export type Trace = { method: string; path: string; status: number; elapsed: number; request: unknown; response: unknown };
type ExportFloor = { floor: number; nodes: { id: string; name: string; type: string; x: number; y: number }[];
  connections: [string, string, number][]; node_distances_m: Record<string, number> };
export type ExportGraph = { building: string; version: string; floors: ExportFloor[] };

export function checkExport(value: ExportGraph, internal: Building): string[] {
  const keys = (v: object, expected: string) => Object.keys(v).sort().join(' ') === expected;
  if (!value || !keys(value, 'building floors version') || !Array.isArray(value.floors)) return ['Unexpected top-level fields.'];
  const issues: string[] = [];
  if (value.building !== internal.name || value.version !== internal.schema_version || value.floors.length !== internal.floors.length)
    issues.push('Building identity, version or floor count differs.');
  value.floors.forEach((f, i) => {
    const expected = internal.floors[i];
    if (!expected || !keys(f, 'connections floor node_distances_m nodes') || f.floor !== expected.level ||
        !Array.isArray(f.nodes) || !Array.isArray(f.connections) || !f.node_distances_m || Array.isArray(f.node_distances_m)) {
      issues.push('Unexpected floor fields or level.'); return;
    }
    const expectedNodes = new Map(internal.navigation_nodes.filter(n => n.floor_id === expected.floor_id).map(n => [n.node_id, n]));
    const expectedEdges = new Map(internal.navigation_edges.filter(e => e.floor_id === expected.floor_id).map(e => [JSON.stringify([e.source, e.target]), e.cost]));
    for (const node of f.nodes) {
      const original = node && expectedNodes.get(node.id);
      if (!original || !keys(node, 'id name type x y') || node.x !== original.x || node.y !== original.y ||
          typeof node.name !== 'string' || typeof node.type !== 'string') {
        issues.push(`Floor ${f.floor} has an invalid, duplicate or moved node.`); break;
      }
      expectedNodes.delete(node.id);
    }
    for (const edge of f.connections) {
      const key = Array.isArray(edge) && JSON.stringify(edge.slice(0, 2));
      if (!key || edge.length !== 3 || expectedEdges.get(key) !== edge[2]) {
        issues.push(`Floor ${f.floor} has an invalid directed connection or cost.`); break;
      }
      expectedEdges.delete(key);
    }
    if (expectedNodes.size || expectedEdges.size) issues.push(`Floor ${f.floor} is missing nodes or connections.`);
    if (expected.metres_per_pixel == null && Object.keys(f.node_distances_m).length) issues.push(`Floor ${f.floor} has distances without a scale.`);
  });
  return issues;
}

export type ObjectDetection = { id: string; label: string; confidence: number; box: [number, number, number, number];
  polygon: Point[] | null; floor_id: string; source: string };
type GraphCounts = { node_count: number; edge_count: number; weak_components: number };
export type ObjectReport = { model: string; device: string; inference_ms: number; detections: ObjectDetection[];
  proposals: { detection_id: string; region_id?: string | null; kind: string; reason: string;
    polygon?: Point[] | null; candidate_id?: string | null }[];
  room_types: { region_id: string; type: string; verified: boolean; ocr_labels: string[]; object_ids: string[] }[];
  reviews: Record<string, 'approved' | 'rejected'>;
  opencv_graph: GraphCounts; current_graph: GraphCounts };
