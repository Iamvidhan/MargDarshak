import { useCallback, useEffect, useMemo, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import MapView, { stages } from './MapView';
import type { Layers, Stage } from './MapView';
import { checkExport } from './contracts';
import type { Point, ObjectReport, ApiError, Building, ExportGraph, Job, NavNode, Route, RoutingRequest, Scenario, Trace } from './contracts';

const BASE = '/api/testing';
const EMPTY: string[] = [];
const formatError = (error: unknown) => error instanceof Error ? error.message : String(error);

function Icon({ name }: { name: 'logo' | 'upload' | 'map' | 'route' | 'code' | 'layers' }) {
  const paths = {
    logo: 'M3 11 12 3l9 8-9 10L3 11Zm6 0 3-3 3 3-3 4-3-4Z',
    upload: 'M12 16V4m-5 5 5-5 5 5M4 16v4h16v-4',
    map: 'm3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3V6Zm6-3v15m6-12v15',
    route: 'M6 18h9a4 4 0 0 0 0-8H9a3 3 0 0 1 0-6h6m0 0-3-3m3 3-3 3M6 15a3 3 0 1 0 0 6 3 3 0 0 0 0-6Z',
    code: 'm8 6-6 6 6 6m8-12 6 6-6 6M14 4l-4 16',
    layers: 'm12 3 9 5-9 5-9-5 9-5ZM3 12l9 5 9-5M3 16l9 5 9-5',
  };
  return <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinejoin="round" strokeLinecap="round"><path d={paths[name]} /></svg>;
}

function Section({ title, icon, children }: { title: string; icon: 'upload' | 'route' | 'layers'; children: ReactNode }) {
  return <section className="section"><h2><Icon name={icon} />{title}</h2>{children}</section>;
}

export function downloadJson(value: unknown, filename: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function JsonView({ value, filename }: { value: unknown; filename: string }) {
  const [copied, setCopied] = useState('');
  const text = useMemo(() => JSON.stringify(value, null, 2) ?? '', [value]);
  if (value == null) return <p className="muted">No JSON to inspect yet.</p>;
  const previewLimit = 220_000;
  return <div className="json-view">
    <div className="toolbar"><button onClick={async () => {
      try { await navigator.clipboard.writeText(text); setCopied('Copied'); }
      catch { setCopied('Clipboard unavailable'); }
    }}>Copy JSON</button><button onClick={() => downloadJson(value, filename)}>Download JSON</button>
    <span role="status">{copied}</span></div>
    {text.length > previewLimit && <p className="muted">Preview limited to {previewLimit.toLocaleString()} characters. Copy and download include the full JSON.</p>}
    <pre>{text.slice(0, previewLimit)}</pre>
  </div>;
}

export default function App() {
  const [demos, setDemos] = useState<Scenario[]>([]);
  const [connected, setConnected] = useState<'checking' | 'online' | 'offline'>('checking');
  const [demo, setDemo] = useState('simple');
  const [name, setName] = useState('');
  const [level, setLevel] = useState('1');
  const [convention, setConvention] = useState('unclassified');
  const [image, setImage] = useState<File>();
  const [corrections, setCorrections] = useState<File>();
  const [traces, setTraces] = useState<Trace[]>([]);
  const [trace, setTrace] = useState(0);
  const [pending, setPending] = useState(false);
  const [routing, setRouting] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [job, setJob] = useState<Job>();
  const [building, setBuilding] = useState<Building>();
  const [graph, setGraph] = useState<ExportGraph>();
  const [issues, setIssues] = useState<string[]>([]);
  const [floorId, setFloor] = useState('');
  const [sourceFloor, setSourceFloor] = useState('');
  const [destinationFloor, setDestinationFloor] = useState('');
  const [source, setSource] = useState('');
  const [destination, setDestination] = useState('');
  const [accessible, setAccessible] = useState(false);
  const [avoidStairs, setAvoidStairs] = useState(false);
  const [error, setError] = useState('');
  const [routeError, setRouteError] = useState('');
  const [route, setRoute] = useState<Route | null>(null);
  const [elapsed, setElapsed] = useState<number>();
  const [objects, setObjects] = useState<ObjectReport>();
  const [objectError, setObjectError] = useState('');
  const [objectBusy, setObjectBusy] = useState(false);
  const [threshold, setThreshold] = useState(.25);
  const [tiles, setTiles] = useState(true);
  const [hiddenClasses, setHiddenClasses] = useState<string[]>([]);
  const [component, setComponent] = useState('');
  const [marking, setMarking] = useState(false);
  const [marksPicked, setMarks] = useState<Point[]>([]);
  const [doorError, setDoorError] = useState('');
  const [rebuilding, setRebuilding] = useState(false);
  const [selected, setSelected] = useState<NavNode | null>(null);
  const [stage, setStage] = useState<Stage>('Graph');
  const [layers, setLayers] = useState<Layers>({ walls: false, labels: true, nodes: true, edges: true });
  const [panel, setPanel] = useState('Validation');
  const [demoResults, setDemoResults] = useState<Record<string, 'pass' | 'fail'>>({});

  const request = useCallback(async <T,>(path: string, method = 'GET', payload?: unknown, form?: FormData): Promise<{ data: T; elapsed: number }> => {
    const started = performance.now();
    let status = 0;
    let data: unknown = null;
    try {
      const response = await fetch(path, { method,
        headers: payload == null || form ? undefined : { 'Content-Type': 'application/json' },
        body: form ?? (payload === undefined ? undefined : JSON.stringify(payload)),
      });
      status = response.status;
      const raw = await response.text();
      try { data = JSON.parse(raw); }
      catch { data = raw; }
      setConnected([502, 503, 504].includes(status) && typeof data === 'string' ? 'offline' : 'online');
      if (!response.ok) {
        const detail = data as { error?: ApiError; detail?: unknown };
        if (detail?.error) throw new Error(`${detail.error.code} · ${detail.error.message ?? 'Request failed'}`);
        throw new Error(`HTTP ${status} · ${detail?.detail ? JSON.stringify(detail.detail) : raw}`);
      }
      if (typeof data === 'string' || data === null) throw new Error('The backend returned an unexpected response.');
      return { data: data as T, elapsed: performance.now() - started };
    } catch (caught) {
      if (!status) { setConnected('offline'); data = { network_error: formatError(caught) }; }
      throw caught;
    } finally {
      setTraces(previous => [{ path, method, status, elapsed: performance.now() - started, request: payload ?? null, response: data }, ...previous].slice(0, 30));
      setTrace(0);
    }
  }, []);

  const refresh = useCallback(async () => {
    try { setDemos((await request<Scenario[]>(`${BASE}/scenarios`)).data); setError(''); }
    catch (caught) { setError(formatError(caught)); }
  }, [request]);
  useEffect(() => { void refresh(); }, [refresh]);

  function resetRoute() {
    setRoute(null); setRouteError(''); setSource(''); setDestination(''); setSelected(null);
    setAccessible(false); setAvoidStairs(false); setElapsed(undefined);
    setSourceFloor(building?.floors[0].floor_id ?? ''); setDestinationFloor(building?.floors[0].floor_id ?? '');
  }

  async function ingest(scenario?: string) {
    if (!scenario && !image) return;
    setPending(true); setError(''); setBuilding(undefined); setGraph(undefined); setIssues([]);
    setStage('Graph'); setPanel('Validation'); setObjects(undefined); setObjectError(''); setComponent(''); setMarking(false); setMarks([]); setDoorError(''); resetRoute(); setJob({ status: 'queued', stage: 'Submitting', history: [] });
    try {
      let jobId: string;
      if (scenario) {
        jobId = (await request<{ job_id: string }>(`${BASE}/demo`, 'POST', { scenario, name: name || null, floor: Number(level) })).data.job_id;
      } else {
        const form = new FormData();
        form.set('image', image!); form.set('name', name || image!.name); form.set('floor', level); form.set('convention', convention);
        if (corrections) form.set('corrections', corrections);
        const fields = Object.fromEntries([...form.entries()].map(([key, value]) => [
          key, typeof value === 'string' ? value : { filename: value.name, bytes: value.size, content_type: value.type },
        ]));
        jobId = (await request<{ job_id: string }>(`${BASE}/upload`, 'POST', fields, form)).data.job_id;
      }
      let result: Job;
      do {
        result = (await request<Job>(`${BASE}/jobs/${jobId}`)).data;
        setJob(result);
        if (result.status === 'queued' || result.status === 'running') await new Promise(resolve => setTimeout(resolve, 450));
      } while (result.status === 'queued' || result.status === 'running');
      if (result.status === 'failed') throw new Error(`${result.error?.code} · ${result.error?.message}`);
      const next = (await request<Building>(`${BASE}/buildings/${result.building_id}`)).data;
      const first = next.floors[0].floor_id;
      setBuilding(next); setFloor(first); setSourceFloor(first); setDestinationFloor(first);
      if (scenario && result.scenario) {
        const outcome = result.scenario;
        setDemoResults(previous => ({ ...previous, [scenario]: outcome.passed ? 'pass' : 'fail' }));
        setRoute(outcome.route ?? null);
        setElapsed(outcome.elapsed_ms);
        setRouteError(outcome.error ? `${outcome.error.code} · ${outcome.error.message}` : '');
        if (outcome.request) {
          setAccessible(outcome.request.preferences.wheelchair_accessible);
          setAvoidStairs(!!outcome.request.preferences.avoid_stairs);
          const find = (label: string) => next.regions.find(r => r.label?.toLowerCase() === label.toLowerCase());
          const from = find(outcome.request.start), to = find(outcome.request.destination);
          setSource(from?.region_id ?? outcome.request.start);
          setDestination(to?.region_id ?? outcome.request.destination);
          if (from) setSourceFloor(from.floor_id);
          if (to) setDestinationFloor(to.floor_id);
        }
      }
    } catch (caught) {
      setError(formatError(caught));
      if (scenario) setDemoResults(previous => ({ ...previous, [scenario]: 'fail' }));
    } finally { setPending(false); }
  }

  async function calculate(event: FormEvent) {
    event.preventDefault();
    if (!building) return;
    setRouting(true); setRoute(null); setRouteError(''); setElapsed(undefined);
    const resolve = (value: string, floor: string) => {
      const anchors = building.floors.find(f => f.floor_id === floor)?.label_observations.filter(o =>
        o.anchor_node_id && o.detection.text.trim().replace(/[.:]+$/, '').toLowerCase() === value.trim().replace(/[.:]+$/, '').toLowerCase());
      if (anchors?.length === 1) return anchors[0].anchor_node_id!;
      const matching = building.regions.filter(r => r.floor_id === floor && [r.label, ...r.aliases].some(label => label?.toLowerCase() === value.trim().toLowerCase()));
      return matching.length === 1 ? matching[0].region_id : value;
    };
    const payload: RoutingRequest = { start: resolve(source, sourceFloor), destination: resolve(destination, destinationFloor),
      preferences: { wheelchair_accessible: accessible, avoid_stairs: avoidStairs } };
    try {
      const result = await request<Route>(`${BASE}/buildings/${building.building_id}/route`, 'POST', payload);
      setRoute(result.data); setElapsed(result.elapsed);
      if (result.data.floor_paths[0].floor_id !== floorId) setObjects(undefined);
      setFloor(result.data.floor_paths[0].floor_id); setStage('Graph');
    } catch (caught) { setRouteError(formatError(caught)); }
    finally { setRouting(false); }
  }

  async function confirmDoor(selection: { candidate_id: string } | { segment: Point[] }) {
    if (!building) return;
    setRebuilding(true); setDoorError('');
    try {
      const { data: { job_id } } = await request<{job_id: string}>(
        `${BASE}/buildings/${building.building_id}/doors`, 'POST', { floor_id: floorId, ...selection });
      await loadRevision(job_id);
    } catch (caught) { setDoorError(formatError(caught)); }
    finally { setRebuilding(false); }
  }

  async function loadRevision(job_id: string) {
    let result: Job;
    do {
      result = (await request<Job>(`${BASE}/jobs/${job_id}`)).data;
      if (result.status === 'queued' || result.status === 'running') await new Promise(resolve => setTimeout(resolve, 450));
    } while (result.status === 'queued' || result.status === 'running');
    if (result.status === 'failed') throw new Error(`${result.error?.code} · ${result.error?.message}`);
    setBuilding((await request<Building>(`${BASE}/buildings/${result.building_id}`)).data);
    setJob(result); setSelected(null); setComponent(''); setRoute(null); setRouteError('');
    setGraph(undefined); setMarks([]); setMarking(false);
    setObjects(undefined);
  }

  async function inspectObjects() {
    if (!building) return;
    setObjectBusy(true); setObjectError(''); setObjects(undefined);
    try {
      const response = await request<ObjectReport>(`${BASE}/buildings/${building.building_id}/objects`, 'POST', {
        floor_id: floorId, confidence: threshold, tiled: tiles,
      });
      setObjects(response.data); setHiddenClasses([]);
    } catch (caught) { setObjectError(formatError(caught)); }
    finally { setObjectBusy(false); }
  }

  async function decideObject(detection_id: string, action: 'approve' | 'reject') {
    if (!building) return;
    setObjectBusy(true); setObjectError('');
    try {
      const { data } = await request<{ job_id?: string }>(`${BASE}/buildings/${building.building_id}/objects/review`, 'POST',
        { floor_id: floorId, detection_id, action });
      if (data.job_id) await loadRevision(data.job_id);
      else setObjects(previous => previous && { ...previous, reviews: { ...previous.reviews, [detection_id]: 'rejected' } });
    } catch (caught) { setObjectError(formatError(caught)); }
    finally { setObjectBusy(false); }
  }

  async function exportCorrections() {
    if (!building) return;
    try {
      const result = await request<unknown>(`${BASE}/buildings/${building.building_id}/corrections`);
      downloadJson(result.data, 'corrections.json');
    } catch (caught) { setDoorError(formatError(caught)); }
  }

  async function fetchExport() {
    if (!building) return;
    setExporting(true); setGraph(undefined); setIssues([]); setPanel('Graph export');
    try {
      const result = (await request<ExportGraph>(`/api/navigation/buildings/${building.building_id}/graph`)).data;
      setIssues(checkExport(result, building)); setGraph(result);
    } catch (caught) { setIssues([formatError(caught)]); }
    finally { setExporting(false); }
  }

  const floor = building?.floors.find(f => f.floor_id === floorId);
  const neighbors = useMemo(() => {
    if (!building || !selected) return [];
    return building.navigation_edges.filter(e => e.source === selected.node_id || e.target === selected.node_id);
  }, [building, selected]);
  const nodeRegion = building?.regions.find(r => r.region_id === selected?.region_id);
  const selectedAnchor = floor?.label_observations.find(o => o.anchor_node_id && o.anchor_node_id === selected?.node_id);
  const endpoint = selected?.node_id;
  const accepted = (observation: NonNullable<typeof floor>['label_observations'][number]) =>
    !!observation.anchor_node_id || !!building?.regions.some(r => r.region_id === observation.region_id &&
      r.access_node_id && r.label?.toLowerCase() === observation.detection.text.toLowerCase());
  const floorNodes = building?.navigation_nodes.filter(n => n.floor_id === floorId).length ?? 0;
  const provisional = building?.extraction_warnings.some(w => w.code === 'PROVISIONAL_GEOMETRY' && w.floor_id === floorId);
  const busy = pending || routing || exporting || rebuilding || objectBusy;
  const components = job?.components?.[floorId] ?? [];
  const openings = building?.portals.filter(p => p.floor_id === floorId) ?? [];
  const candidates = openings.filter(p => p.review_status === 'candidate');
  const approved = openings.filter(p => p.review_status !== 'candidate' && p.type !== 'unknown' && p.traversal.available);
  const stageChange = (value: Stage) => { setStage(value); if (['Validation', 'OCR', 'Openings', 'Walkable', 'Semantics'].includes(value)) setPanel('Validation'); };
  const location = (kind: 'Source' | 'Destination', floorValue: string, changeFloor: (v: string) => void, value: string, change: (v: string) => void) => (
    <div className="location">
      <label>{kind}<input required placeholder={kind === 'Source' ? 'Search rooms or enter an ID' : 'Choose a destination'} list={`locations-${kind}`}
        value={value} onChange={e => change(e.target.value)} /></label>
      <label className="compact">Floor<select aria-label={`${kind} floor`} value={floorValue} onChange={e => { changeFloor(e.target.value); change(''); }}>
        {building?.floors.map(f => <option value={f.floor_id} key={f.floor_id}>{f.level}</option>)}
      </select></label>
      <datalist id={`locations-${kind}`}>{building?.regions.filter(r => r.floor_id === floorValue && r.access_node_id).map(r =>
        <option key={r.region_id} value={r.region_id}>{r.label ?? r.region_id}</option>)}
      {building?.floors.find(f => f.floor_id === floorValue)?.label_observations.filter(o => o.anchor_node_id).map(o =>
        <option key={o.anchor_node_id!} value={o.anchor_node_id!}>{o.detection.text}</option>)}</datalist>
    </div>
  );

  return <>
    <header className="topbar">
      <div className="brand"><span className="brand-icon"><Icon name="logo" /></span><div><strong>MargDarshak</strong><span>Navigation lab</span></div></div>
      <div className="top-right"><span className={`connection ${connected}`}><i />{connected === 'online' ? 'Backend connected' : connected === 'offline' ? 'Backend offline' : 'Checking backend'}</span>
        <button onClick={() => void refresh()} aria-label="Reconnect backend">↻</button></div>
    </header>
    <main>
      <div className="intro"><div><h1>Navigation testing</h1><p>Inspect ingestion, validate the map, and test routes against the live engine.</p></div>
        {building && <div className="build-meta"><span>{building.floors.length} {building.floors.length === 1 ? 'floor' : 'floors'}</span><span>{building.navigation_nodes.length.toLocaleString()} nodes</span><span>{building.navigation_edges.length.toLocaleString()} edges</span></div>}</div>
      <div className="workspace">
        <aside className="card sidebar">
          <Section title="Floor plan" icon="upload">
            <form className="form" onSubmit={e => { e.preventDefault(); void ingest(); }}>
              <label className="file-drop"><Icon name="upload" /><span>{image?.name ?? 'Choose floor plan'}</span><small>PNG or JPEG</small>
                <input aria-label="Floor plan file" type="file" accept=".png,.jpg,.jpeg" onChange={e => setImage(e.target.files?.[0])} /></label>
              <div className="location"><label>Building name<input placeholder="Optional name" value={name} onChange={e => setName(e.target.value)} /></label>
                <label className="compact">Floor<input type="number" required value={level} onChange={e => setLevel(e.target.value)} /></label></div>
              <label>Drawing convention<select value={convention} onChange={e => setConvention(e.target.value)}><option value="unclassified">Unclassified plan</option><option value="tinted_v1">Tinted fixture palette</option></select></label>
              <label className="correction">Corrections <small>Optional</small><input type="file" accept=".json,application/json" onChange={e => setCorrections(e.target.files?.[0])} /></label>
              <button className="primary" disabled={!image || busy}>Run ingestion</button>
            </form>
            {pending && <p className="activity" role="status"><i />{job?.stage ?? 'Submitting'}</p>}
            {error && <p className="error" role="alert">{error}</p>}
          </Section>
          <Section title="Demo scenarios" icon="layers">
            <div className="demo-select"><label className="sr-only" htmlFor="demo">Demo scenario</label><select id="demo" value={demo} onChange={e => setDemo(e.target.value)}>
              {demos.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
            </select><button onClick={() => void ingest(demo)} disabled={!demos.length || busy}>Run demo</button></div>
            <div className="scenarios">{demos.map(item => <button key={item.id} disabled={busy} onClick={() => { setDemo(item.id); void ingest(item.id); }}>
              <span>{item.name}</span><span className={demoResults[item.id] ?? 'demo-idle'} aria-hidden={!demoResults[item.id]}>{demoResults[item.id] ?? '›'}</span></button>)}</div>
          </Section>
        </aside>

        <section className="card map-card">
          <div className="map-header"><div><span className="section-kicker"><Icon name="map" /> Floor-plan inspector</span><h2>{building?.name ?? 'Map workspace'}</h2></div>
            {building && <label className="floor-picker">Map floor<select value={floorId} disabled={busy} onChange={e => { setFloor(e.target.value); setSelected(null); setObjects(undefined); setObjectError(''); setComponent(''); setMarks([]); setMarking(false); }}>
              {building.floors.map(f => <option value={f.floor_id} key={f.floor_id}>{f.name}</option>)}</select></label>}</div>
          <div className="tabs stages" aria-label="Pipeline stages">{stages.map(item => <button key={item} aria-pressed={item === stage} onClick={() => stageChange(item)}>{item}</button>)}</div>
          {building && floor ? <MapView key={`${building.building_id}:${floorId}`} {...{ building, floor, stage, layers, selected, route }}
            disconnected={job?.disconnected?.[floorId] ?? EMPTY} onSelect={setSelected}
            component={component ? components[Number(component)] : undefined}
            objects={objects?.detections.filter(d => d.confidence >= threshold && !hiddenClasses.includes(d.label)) ?? []}
            marksPicked={marksPicked}
            onMark={stage === 'Openings' && marking ? point => setMarks(previous => previous.length === 2 ? [point] : [...previous, point]) : undefined} /> :
            <div className="map-frame empty"><span className="empty-icon"><Icon name="map" /></span><h3>{pending ? 'Processing floor plan' : 'No floor plan loaded'}</h3>
              <p>{pending ? job?.stage : 'Upload a plan or run a demo to inspect the map.'}</p>
              {!pending && <button className="primary" disabled={!demos.length} onClick={() => void ingest('simple')}>Load simple demo</button>}</div>}
          <div className="map-footer">
            {floor && components.length > 0 && <label>Graph component<select value={component} onChange={e => { setComponent(e.target.value); setSelected(null); }}>
              <option value="">All {components.length} components</option>
              {components.map((group, i) => <option key={i} value={i}>Component {i + 1} · {group.length} nodes</option>)}
            </select></label>}
            {floor && stage === 'Objects' && <section>
              <div className="toolbar">
                <label>Confidence threshold <input type="number" min=".01" max="1" step=".05" value={threshold}
                  onChange={e => setThreshold(Number(e.target.value))} /></label>
                <label className="toggle"><input type="checkbox" checked={tiles} onChange={e => setTiles(e.target.checked)} />Tiled inference</label>
                <button disabled={busy || threshold < .01 || threshold > 1} onClick={() => void inspectObjects()}>
                  {objectBusy ? 'Processing…' : 'Run local YOLO'}
                </button>
              </div>
              {objectError && <p role="alert" className="error">{objectError}</p>}
              {objects && <>
                <p>{objects.model} · {objects.device} · {objects.inference_ms} ms · {objects.detections.length} detections</p>
                <p className="muted">OpenCV baseline {objects.opencv_graph.node_count} nodes / {objects.opencv_graph.edge_count} edges / {objects.opencv_graph.weak_components} components
                  {' · '}Current reviewed graph {objects.current_graph.node_count} nodes / {objects.current_graph.edge_count} edges / {objects.current_graph.weak_components} components</p>
                <div className="layer-controls">{[...new Set(objects.detections.map(d => d.label))].map(label =>
                  <label key={label}><input type="checkbox" checked={!hiddenClasses.includes(label)} onChange={e => setHiddenClasses(
                    e.target.checked ? hiddenClasses.filter(value => value !== label) : [...hiddenClasses, label]
                  )} />{label} ({objects.detections.filter(d => d.label === label).length})</label>)}</div>
                <ul className="neighbors">{objects.detections.filter(d => d.confidence >= threshold && !hiddenClasses.includes(d.label)).map(d => {
                  const proposal = objects.proposals.find(p => p.detection_id === d.id);
                  const review = objects.reviews[d.id];
                  return <li key={d.id}>
                    <strong>{d.label} · {Math.round(d.confidence * 100)}%</strong> · {review ?? proposal?.reason}
                    {!review && proposal?.kind !== 'evidence' && <div className="toolbar">
                      <button disabled={busy || !(proposal?.polygon || proposal?.candidate_id)} onClick={() => void decideObject(d.id, 'approve')}>Approve</button>
                      <button disabled={busy} onClick={() => void decideObject(d.id, 'reject')}>Reject</button>
                    </div>}
                  </li>;
                })}</ul>
                {objects.room_types.length > 0 && <details><summary>Provisional room evidence</summary><ul>{objects.room_types.map(room =>
                  <li key={`${room.region_id}:${room.type}`}>{room.type} · {room.region_id} · {room.object_ids.length} objects
                    {room.ocr_labels.length ? ` · OCR ${room.ocr_labels.join(', ')}` : ''}</li>)}</ul></details>}
              </>}
            </section>}
            {floor && stage === 'Openings' && <>
              <div className="toolbar">
                <button disabled={busy} onClick={() => { setMarking(!marking); setMarks([]); setDoorError(''); }}>{marking ? 'Cancel marking' : 'Mark doorway'}</button>
                <button disabled={busy || marksPicked.length !== 2} onClick={() => void confirmDoor({ segment: marksPicked })}>Confirm marked doorway</button>
                <button disabled={busy} onClick={() => void exportCorrections()}>Export corrections</button>
              </div>
              {marking && <p className="muted">Click one walkable point on each side of the doorway. {marksPicked.length}/2 marked.</p>}
              {rebuilding && <p role="status">Validating doorway and rebuilding graph…</p>}
              {doorError && <p role="alert" className="error">{doorError}</p>}
              <p className="muted">{candidates.length} detected candidates · {approved.length} accepted · {openings.length - candidates.length - approved.length} disabled</p>
              {candidates.length > 0 && <ul>{candidates.map(p => <li key={p.portal_id}>
                {p.portal_id} · {Math.round((p.confidence ?? 0) * 100)}% confidence
                <button disabled={busy} onClick={() => void confirmDoor({ candidate_id: p.portal_id })}>Approve {p.portal_id}</button>
              </li>)}</ul>}
            </>}

            <div className="layer-controls">{(Object.keys(layers) as (keyof Layers)[]).map(key =>
              <label key={key}><input type="checkbox" checked={layers[key]} onChange={e => setLayers({ ...layers, [key]: e.target.checked })} />{key === 'labels' ? 'OCR labels' : key}</label>)}</div>
            <div className="legend"><span><i className="legend-route" />Route</span><span><i className="legend-candidate" />Unverified opening</span><span><i className="legend-disconnected" />Disconnected</span></div>
          </div>
        </section>

        <aside className="card sidebar right">
          <Section title="Route testing" icon="route">
            <form className="form" onSubmit={calculate}>
              <fieldset disabled={!building || busy}>
                {location('Source', sourceFloor, setSourceFloor, source, setSource)}
                {location('Destination', destinationFloor, setDestinationFloor, destination, setDestination)}
                <label className="toggle"><input type="checkbox" checked={accessible} onChange={e => setAccessible(e.target.checked)} />Wheelchair accessible</label>
                <label className="toggle"><input type="checkbox" checked={avoidStairs} onChange={e => setAvoidStairs(e.target.checked)} />Avoid stairs</label>
                <div className="toolbar"><button className="primary">{routing ? 'Calculating…' : 'Calculate route'}</button><button type="button" onClick={resetRoute}>Reset</button></div>
              </fieldset>
            </form>
            {routeError && <p className="error" role="alert">{routeError}</p>}
            {route && <div className="route-result">
              <div className="route-stats"><strong>{route.cost.toFixed(2)}</strong><span>relative cost</span>{elapsed != null && <small>{elapsed.toFixed(0)} ms {job?.scenario?.route === route ? 'backend' : 'round trip'}</small>}</div>
              <p>Visited floors {route.floor_paths.map(p => building?.floors.find(f => f.floor_id === p.floor_id)?.level ?? p.floor_id).join(' → ')}</p>
              {route.floor_transitions.map((transition, index) => <p key={index}>{transition.type} · {transition.connection_id} · {transition.from_floor_id} → {transition.to_floor_id}</p>)}
              <ol>{route.steps.map((step, index) => <li key={index}>{step.instruction}{step.distance_unit === 'm' && step.distance != null && <small> {step.distance} m</small>}</li>)}</ol>
            </div>}
          </Section>
          <Section title="Node details" icon="layers">
            {!selected ? <p className="muted">Select a node on the map to inspect it or use it as a route endpoint.</p> : <>
              <strong>{selectedAnchor?.detection.text ?? nodeRegion?.label ?? selected.type}</strong>
              {objects?.room_types.filter(room => room.region_id === selected.region_id).map(room =>
                <p className="muted" key={room.type}>Provisional {room.type} · {room.object_ids.length} supporting objects
                  {room.ocr_labels.length ? ` · ${room.ocr_labels.join(', ')}` : ''}</p>)}<code className="node-id">{selected.node_id}</code>
              <p className="muted">{selected.type} · {selected.source} · ({selected.x}, {selected.y}) px</p>
              <div className="toolbar"><button disabled={!endpoint || busy} onClick={() => { setSourceFloor(selected.floor_id); setSource(endpoint!); }}>Set source</button>
                <button disabled={!endpoint || busy} onClick={() => { setDestinationFloor(selected.floor_id); setDestination(endpoint!); }}>Set destination</button></div>
              <details><summary>{neighbors.length} incident edges</summary><ul className="neighbors">{neighbors.map(e => <li key={`${e.source}:${e.target}`}>
                {e.source === selected.node_id ? 'To' : 'From'} {e.source === selected.node_id ? e.target : e.source} · {e.cost.toFixed(2)}</li>)}</ul></details>
            </>}
          </Section>
        </aside>
      </div>

      <section className="card diagnostics">
        <div className="diagnostics-head"><h2><Icon name="code" /> Integration inspector</h2><div className="toolbar">
          <button disabled={!building} onClick={() => downloadJson(building, 'building.json')}>Download building</button>
          <button disabled={!building || busy} onClick={() => void fetchExport()}>{exporting ? 'Checking…' : 'Check graph export'}</button></div></div>
        <div className="tabs">{['Validation', 'Building JSON', 'Graph export', 'API traffic'].map(item =>
          <button key={item} aria-pressed={panel === item} onClick={() => setPanel(item)}>{item}{item === 'API traffic' && traces.length > 0 ? ` (${traces.length})` : ''}</button>)}</div>
        <div className="panel">
          {panel === 'Validation' && <>
            {job?.scenario && <p className={job.scenario.passed ? 'success' : 'error'}><strong>{job.scenario.passed ? 'PASS' : 'FAIL'}</strong> · {job.scenario.observed}</p>}
            {job?.history.length ? <p className="muted">{job.history.join(' → ')} {job.elapsed_ms != null ? `· ${job.elapsed_ms} ms backend` : ''}</p> : null}
            {floor && <p>Floor status <strong>{floor.extraction_status}</strong> · Scale {floor.metres_per_pixel == null ? 'unavailable (px only)' : `${floor.metres_per_pixel} m/px`}</p>}
            {floor && <p className="muted">
              {job?.wall_counts?.[floorId] ?? '—'} wall components · {floor.label_observations.length} OCR labels · {floor.label_observations.filter(accepted).length} accepted · {floor.label_observations.filter(o => !accepted(o)).length} rejected
              {' · '}{building?.regions.filter(r => r.floor_id === floorId).length} regions
              {' · '}{building?.portals.filter(p => p.floor_id === floorId).length} openings
              {' · '}{floorNodes} nodes · {building?.navigation_edges.filter(e => e.floor_id === floorId).length} horizontal edges
            </p>}
            {floor && !floorNodes && <p className="warning">Empty graph. See the extraction warnings below for missing or unapproved interior geometry.</p>}
            {provisional && <p className="warning">Provisional interior. Barriers and openings require review. The Walkable tab shows the current mask.</p>}
            {building?.extraction_warnings.map((warning, index) => <p className="warning" key={index}><code>{warning.code}</code> {warning.message}</p>)}
            {floor && stage === 'OCR' && <ul>{floor.label_observations.map((o, i) => <li key={i}>{o.detection.text} · {(o.detection.confidence * 100).toFixed(0)}% · {o.status} · {accepted(o) ? 'accepted location' : 'rejected as a route location'}</li>)}</ul>}
            {floor && stage === 'Openings' && <ul>{building?.portals.filter(p => p.floor_id === floorId).map(p => <li key={p.portal_id}>{p.portal_id} · {p.review_status} · {p.review_status === 'candidate' || p.type === 'unknown' || !p.traversal.available ? 'excluded from routing' : 'available'}</li>)}</ul>}
            {job?.validation != null ? <JsonView value={job.validation} filename="validation.json" /> : <p className="muted">Load a building to see validation and extraction warnings.</p>}
          </>}
          {panel === 'Building JSON' && <JsonView value={building} filename="building.json" />}
          {panel === 'Graph export' && <>
            {graph && !issues.length && <p className="success">Graph contract verified · {graph.floors.flatMap(f => f.nodes).length.toLocaleString()} nodes · {graph.floors.reduce((sum, f) => sum + f.connections.length, 0).toLocaleString()} directed connections</p>}
            {issues.map(issue => <p className="error" role="alert" key={issue}>{issue}</p>)}
            <JsonView value={graph} filename="graph.json" />
          </>}
          {panel === 'API traffic' && <>
            <label>Captured request<select value={trace} onChange={e => setTrace(Number(e.target.value))}>
              {traces.map((item, index) => <option key={index} value={index}>{item.method} {item.path} · {item.status || 'network error'} · {item.elapsed.toFixed(0)} ms</option>)}
            </select></label>
            {traces[trace] && <div className="request-grid"><div><h3>Request</h3><JsonView value={traces[trace].request} filename="request.json" /></div>
              <div><h3>Response</h3><JsonView value={traces[trace].response} filename="response.json" /></div></div>}
          </>}
        </div>
      </section>
    </main>
  </>;
}
