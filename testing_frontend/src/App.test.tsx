import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import App from './App';
import { checkExport } from './contracts';
import type { Building } from './contracts';

const building: Building = {
  name: 'Sample building', building_id: 'b', schema_version: '1.0',
  floors: [1, 2].map(level => ({ floor_id: `f${level}`, level, name: `Floor ${level}`, width: 100, height: 100,
    metres_per_pixel: null, extraction_status: 'reviewed', label_observations: [] })),
  regions: [1, 2].map(level => ({ region_id: `r${level}`, floor_id: `f${level}`, type: 'room', label: `Room ${level}`,
    aliases: [], polygon: [[0, 0], [10, 0], [10, 10]], access_node_id: `n${level}` })),
  portals: [], navigation_edges: [], extraction_warnings: [],
  navigation_nodes: [1, 2].map(level => ({ node_id: `n${level}`, floor_id: `f${level}`, region_id: `r${level}`, x: 8, y: 8, type: 'waypoint', source: 'derived' })),
};
const exported = { building: building.name, version: '1.0', floors: building.floors.map((f, index) => ({
  floor: f.level, nodes: [{ id: `n${index + 1}`, name: `Room ${index + 1}`, type: 'room', x: 8, y: 8 }],
  connections: [], node_distances_m: {},
})) };

function response(value: unknown, status = 200) { return new Response(JSON.stringify(value), { status }); }
const fetchMock = vi.fn(async (path: string, init?: RequestInit) => {
  if (path.endsWith('/scenarios')) return response([{ id: 'simple', name: 'Simple floor' }]);
  if (path.endsWith('/upload') || path.endsWith('/demo')) return response({ job_id: 'job' }, 202);
  if (path.endsWith('/job')) return response({ status: 'ready', stage: 'Complete', history: ['OCR', 'Complete'], building_id: 'b' });
  if (path.endsWith('/objects')) return response({
    error: { code: 'DETECTOR_UNAVAILABLE', message: 'Optional YOLO is disabled.' },
  }, 503);
  if (path.endsWith('/graph')) return response(exported);
  if (path.endsWith('/route')) {
    const input = JSON.parse(String(init?.body));
    if (input.destination === 'invalid') return response({ error: { code: 'UNKNOWN_LOCATION', message: 'Invalid room' } }, 422);
    if (input.destination === 'unreachable') return response({ error: { code: 'NO_ROUTE', message: 'No path' } }, 422);
    return response({ cost: 12, floor_paths: [{ floor_id: 'f1', points: [[8, 8], [9, 9]] }], floor_transitions: [],
      steps: [{ instruction: 'Proceed to the room.', distance_unit: 'px', distance: 12 }] });
  }
  return response(building);
});

beforeEach(() => {
  vi.stubGlobal('fetch', fetchMock);
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); fetchMock.mockClear(); });

async function load() {
  render(<App />);
  fireEvent.click(await screen.findByRole('button', { name: 'Simple floor' }));
  await screen.findByRole('heading', { name: building.name });
}

test('renders dashboard and reports backend availability', async () => {
  render(<App />);
  expect(screen.getByRole('heading', { name: 'Navigation testing' })).toBeTruthy();
  expect(await screen.findByText('Backend connected')).toBeTruthy();
  expect(screen.getByText('No floor plan loaded')).toBeTruthy();
});

test('uploads a PNG with floor metadata and displays the graph', async () => {
  render(<App />);
  fireEvent.change(screen.getByLabelText('Floor plan file'), { target: { files: [new File(['pixels'], 'plan.png')] } });
  fireEvent.click(screen.getByRole('button', { name: 'Run ingestion' }));
  await screen.findByLabelText('Interactive floor plan');
  const call = fetchMock.mock.calls.find(([path]) => path.endsWith('/upload'));
  expect((call?.[1]?.body as FormData).get('floor')).toBe('1');
  expect(screen.getByText('unavailable (px only)', { exact: false })).toBeTruthy();
});

test('switches floors and routes through the backend without converting pixels to metres', async () => {
  await load();
  fireEvent.change(screen.getByLabelText('Map floor'), { target: { value: 'f2' } });
  expect((screen.getByLabelText('Map floor') as HTMLSelectElement).value).toBe('f2');
  fireEvent.change(screen.getByLabelText('Source', { exact: true }), { target: { value: 'Room 1' } });
  fireEvent.change(screen.getByLabelText('Destination floor'), { target: { value: 'f2' } });
  fireEvent.change(screen.getByLabelText('Destination', { exact: true }), { target: { value: 'Room 2' } });
  fireEvent.click(screen.getByRole('button', { name: 'Calculate route' }));
  expect(await screen.findByText('Proceed to the room.')).toBeTruthy();
  expect(screen.queryByText('12 m')).toBeNull();
  const call = fetchMock.mock.calls.find(([path]) => path.endsWith('/route'));
  expect(JSON.parse(String(call?.[1]?.body))).toMatchObject({ start: 'r1', destination: 'r2' });
});

test.each([['invalid', 'UNKNOWN_LOCATION'], ['unreachable', 'NO_ROUTE']])('shows the real %s error from the response', async (destination, code) => {
  await load();
  fireEvent.change(screen.getByLabelText('Source', { exact: true }), { target: { value: 'r1' } });
  fireEvent.change(screen.getByLabelText('Destination', { exact: true }), { target: { value: destination } });
  fireEvent.click(screen.getByRole('button', { name: 'Calculate route' }));
  await waitFor(() => expect(screen.getByRole('alert').textContent).toContain(code));
});

test('loads and verifies the graph JSON for export', async () => {
  await load();
  fireEvent.click(screen.getByRole('button', { name: 'Check graph export' }));
  expect(await screen.findByText(/Graph contract verified/)).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Download JSON' })).toBeTruthy();
  expect(checkExport({ ...exported, floors: [{ ...exported.floors[0], node_distances_m: { invented: 1 } }] }, building))
    .toContain('Floor 1 has distances without a scale.');
});

test('reports a disconnected backend', async () => {
  fetchMock.mockRejectedValueOnce(new Error('Connection refused'));
  render(<App />);
  expect(await screen.findByText('Backend offline')).toBeTruthy();
  expect(screen.getByRole('alert').textContent).toContain('Connection refused');
});

test('an unavailable optional detector leaves the building and backend usable', async () => {
  await load();
  fireEvent.click(screen.getByRole('button', { name: /^Objects$/ }));
  fireEvent.click(screen.getByRole('button', { name: 'Run local YOLO' }));
  expect((await screen.findByRole('alert')).textContent).toContain('DETECTOR_UNAVAILABLE');
  expect(screen.getByText('Backend connected')).toBeTruthy();
  expect(screen.getByRole('heading', { name: building.name })).toBeTruthy();
});
