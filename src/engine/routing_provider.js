/**
 * NeuSolver v1.1.0 (NOVA Route) — Real-world road network (OSRM) and
 * elevation profile adapter with strict timeouts, bounded LRU cache,
 * and automatic deterministic fallback to Haversine × road_factor.
 */

import { haversineKm } from '../../physics.js';
import { round } from './models.js';

const DEFAULT_OSRM_BASE_URL = 'https://router.project-osrm.org';
const DEFAULT_ELEVATION_URL = 'https://api.open-elevation.com/api/v1/lookup';
const DEFAULT_TIMEOUT_MS = 2500;
const DEFAULT_CACHE_TTL_MS = 30 * 60 * 1000;
const DEFAULT_CACHE_MAX = 64;

class BoundedLruCache {
  constructor(maxEntries = DEFAULT_CACHE_MAX, ttlMs = DEFAULT_CACHE_TTL_MS) {
    this.maxEntries = maxEntries;
    this.ttlMs = ttlMs;
    this.map = new Map();
  }

  get(key) {
    const entry = this.map.get(key);
    if (!entry) return null;
    if (Date.now() - entry.ts > this.ttlMs) {
      this.map.delete(key);
      return null;
    }
    // Refresh LRU order
    this.map.delete(key);
    this.map.set(key, entry);
    return entry.value;
  }

  set(key, value) {
    if (this.map.has(key)) this.map.delete(key);
    while (this.map.size >= this.maxEntries) {
      const oldest = this.map.keys().next().value;
      this.map.delete(oldest);
    }
    this.map.set(key, { ts: Date.now(), value });
  }

  clear() {
    this.map.clear();
  }
}

const ROUTING_CACHE = new BoundedLruCache();

export function clearRoutingCache() {
  ROUTING_CACHE.clear();
}

function buildCacheKey(nodes, baseUrl) {
  const sig = nodes
    .map((n) => `${n.id}:${Number(n.lat).toFixed(4)},${Number(n.lon).toFixed(4)}`)
    .sort()
    .join('|');
  return `${baseUrl}::${sig}`;
}

async function fetchWithTimeout(fetchImpl, url, options = {}, timeoutMs = DEFAULT_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetchImpl(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

export function buildHaversineMatrix(nodes, roadFactor = 1.15, avgSpeedKmph = 70) {
  const arcs = {};
  for (let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    for (let j = 0; j < nodes.length; j++) {
      if (i === j) continue;
      const b = nodes[j];
      const km = haversineKm(a.lat, a.lon, b.lat, b.lon) * roadFactor;
      const min = (km / Math.max(10, avgSpeedKmph)) * 60;
      arcs[`${a.id}->${b.id}`] = { km: round(km, 4), min: round(min, 3), source: 'haversine' };
    }
  }
  return arcs;
}

export function createRoutingContext(routingResult) {
  if (!routingResult || !routingResult.arcs) {
    return {
      provider: 'haversine',
      fallback_used: false,
      fallback_reason: null,
      getArc: () => null,
      getPolyline: () => null,
      polylines: {},
      elevations_m: {},
    };
  }
  return {
    provider: routingResult.provider,
    fallback_used: Boolean(routingResult.fallback_used),
    fallback_reason: routingResult.fallback_reason ?? null,
    getArc: (fromId, toId) => {
      if (!fromId || !toId || fromId === toId) return null;
      return routingResult.arcs[`${fromId}->${toId}`] ?? null;
    },
    getPolyline: (fromId, toId) => {
      if (!fromId || !toId || fromId === toId) return null;
      return routingResult.polylines?.[`${fromId}->${toId}`] ?? null;
    },
    polylines: routingResult.polylines ?? {},
    elevations_m: routingResult.elevations_m ?? {},
  };
}

/**
 * Resolve driving distances, durations, route polylines, and optional DEM elevations
 * for a lat/lon problem. Falls back cleanly to deterministic Haversine × road_factor
 * when offline, rate-limited, or timing out.
 */
export async function resolveRouting(problem, options = {}) {
  const requestedProvider = options.routing_provider ?? problem?.routing_provider ?? 'haversine';
  const roadFactor = problem?.road_factor ?? 1.15;
  const allNodes = [problem.depot, ...problem.customers, ...problem.stations];
  const geoNodes = allNodes.filter((n) => Number.isFinite(n.lat) && Number.isFinite(n.lon));

  if (requestedProvider !== 'osrm' || problem?.coord_mode !== 'latlon' || geoNodes.length < 2) {
    const reason = requestedProvider === 'osrm' && problem?.coord_mode !== 'latlon'
      ? 'planar coordinates require haversine/euclidean mode'
      : null;
    return {
      provider: 'haversine',
      requested_provider: requestedProvider,
      fallback_used: requestedProvider === 'osrm' && reason !== null,
      fallback_reason: reason,
      cache_hit: false,
      arcs: buildHaversineMatrix(geoNodes, roadFactor),
      polylines: {},
      elevations_m: {},
    };
  }

  // Respect public OSRM table limit (max 40 coordinates per request cleanly)
  if (geoNodes.length > 40) {
    return {
      provider: 'haversine',
      requested_provider: 'osrm',
      fallback_used: true,
      fallback_reason: `node count (${geoNodes.length}) exceeds OSRM table batch cap (40)`,
      cache_hit: false,
      arcs: buildHaversineMatrix(geoNodes, roadFactor),
      polylines: {},
      elevations_m: {},
    };
  }

  const baseUrl = String(options.osrmBaseUrl ?? process.env.OSRM_BASE_URL ?? DEFAULT_OSRM_BASE_URL).replace(/\/+$/, '');
  const elevationUrl = String(options.elevationUrl ?? process.env.ELEVATION_API_URL ?? DEFAULT_ELEVATION_URL);
  const timeoutMs = Math.max(200, Math.min(10000, Number(options.timeoutMs ?? DEFAULT_TIMEOUT_MS)));
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const includePolylines = options.includePolylines !== false;
  const includeElevation = options.includeElevation === true;

  const cacheKey = buildCacheKey(geoNodes, `${baseUrl}|poly:${includePolylines ? 1 : 0}|elev:${includeElevation ? 1 : 0}`);
  const cached = options.bypassCache ? null : ROUTING_CACHE.get(cacheKey);
  if (cached) {
    return { ...cached, cache_hit: true };
  }

  if (typeof fetchImpl !== 'function') {
    return {
      provider: 'haversine',
      requested_provider: 'osrm',
      fallback_used: true,
      fallback_reason: 'fetch implementation unavailable',
      cache_hit: false,
      arcs: buildHaversineMatrix(geoNodes, roadFactor),
      polylines: {},
      elevations_m: {},
    };
  }

  const coordStr = geoNodes.map((n) => `${Number(n.lon).toFixed(6)},${Number(n.lat).toFixed(6)}`).join(';');
  const tableUrl = `${baseUrl}/table/v1/driving/${coordStr}?annotations=distance,duration`;

  let arcs = {};
  const polylines = {};
  const elevations_m = {};

  try {
    const resp = await fetchWithTimeout(fetchImpl, tableUrl, { method: 'GET' }, timeoutMs);
    if (!resp || !resp.ok) {
      throw new Error(`OSRM table HTTP ${resp ? resp.status : 'no_response'}`);
    }
    const data = await resp.json();
    if (!data || data.code !== 'Ok' || !Array.isArray(data.distances) || !Array.isArray(data.durations)) {
      throw new Error(`OSRM invalid table payload (${data?.code ?? 'unknown'})`);
    }

    for (let i = 0; i < geoNodes.length; i++) {
      for (let j = 0; j < geoNodes.length; j++) {
        if (i === j) continue;
        const a = geoNodes[i];
        const b = geoNodes[j];
        const rawDistM = data.distances[i]?.[j];
        const rawDurS = data.durations[i]?.[j];
        if (Number.isFinite(rawDistM) && rawDistM >= 0 && Number.isFinite(rawDurS) && rawDurS >= 0) {
          arcs[`${a.id}->${b.id}`] = {
            km: round(rawDistM / 1000.0, 4),
            min: round(rawDurS / 60.0, 3),
            source: 'osrm',
          };
        } else {
          // Graceful per-pair Haversine fallback for unroutable water/remote legs
          const hKm = haversineKm(a.lat, a.lon, b.lat, b.lon) * roadFactor;
          arcs[`${a.id}->${b.id}`] = {
            km: round(hKm, 4),
            min: round((hKm / 70.0) * 60.0, 3),
            source: 'haversine_pair_fallback',
          };
        }
      }
    }

    // Optional route polyline fetch for requested pairs (capped to prevent rate-limiting)
    if (includePolylines && Array.isArray(options.polylinePairs) && options.polylinePairs.length > 0) {
      const nodeById = new Map(geoNodes.map((n) => [n.id, n]));
      const pairs = options.polylinePairs.slice(0, 24);
      await Promise.all(
        pairs.map(async ([fromId, toId]) => {
          const a = nodeById.get(fromId);
          const b = nodeById.get(toId);
          if (!a || !b) return;
          try {
            const routeUrl = `${baseUrl}/route/v1/driving/${a.lon.toFixed(6)},${a.lat.toFixed(6)};${b.lon.toFixed(6)},${b.lat.toFixed(6)}?overview=simplified&geometries=geojson`;
            const rResp = await fetchWithTimeout(fetchImpl, routeUrl, { method: 'GET' }, timeoutMs);
            if (!rResp || !rResp.ok) return;
            const rData = await rResp.json();
            const coords = rData?.routes?.[0]?.geometry?.coordinates;
            if (Array.isArray(coords) && coords.length >= 2) {
              // Convert GeoJSON [lon, lat] -> Leaflet [lat, lon]
              polylines[`${fromId}->${toId}`] = coords.map(([lon, lat]) => [round(lat, 5), round(lon, 5)]);
            }
          } catch {
            // Individual polyline failures are non-fatal
          }
        }),
      );
    }

    // Optional Open-Elevation lookup
    if (includeElevation) {
      try {
        const locations = geoNodes.map((n) => ({ latitude: n.lat, longitude: n.lon }));
        const eResp = await fetchWithTimeout(
          fetchImpl,
          elevationUrl,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ locations }),
          },
          timeoutMs,
        );
        if (eResp && eResp.ok) {
          const eData = await eResp.json();
          if (Array.isArray(eData?.results)) {
            geoNodes.forEach((n, idx) => {
              const elev = Number(eData.results[idx]?.elevation);
              if (Number.isFinite(elev)) elevations_m[n.id] = round(elev, 1);
            });
          }
        }
      } catch {
        // Non-fatal; keep existing node.elevation_m values
      }
    }

    const result = {
      provider: 'osrm',
      requested_provider: 'osrm',
      fallback_used: false,
      fallback_reason: null,
      cache_hit: false,
      arcs,
      polylines,
      elevations_m,
    };
    ROUTING_CACHE.set(cacheKey, result);
    return result;
  } catch (err) {
    return {
      provider: 'haversine',
      requested_provider: 'osrm',
      fallback_used: true,
      fallback_reason: err?.name === 'AbortError' ? `OSRM timeout after ${timeoutMs}ms` : String(err?.message ?? err),
      cache_hit: false,
      arcs: buildHaversineMatrix(geoNodes, roadFactor),
      polylines: {},
      elevations_m: {},
    };
  }
}

/**
 * Fetch exact GeoJSON road polylines for solved ground route legs when OSRM is enabled.
 */
export async function fetchSolvedPolylines(problem, routesObj, options = {}) {
  const baseUrl = String(options.osrmBaseUrl ?? process.env.OSRM_BASE_URL ?? DEFAULT_OSRM_BASE_URL).replace(/\/+$/, '');
  const timeoutMs = Math.max(200, Math.min(8000, Number(options.timeoutMs ?? DEFAULT_TIMEOUT_MS)));
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  if (typeof fetchImpl !== 'function' || problem?.coord_mode !== 'latlon') return {};

  const nodeById = new Map([
    [problem.depot.id, problem.depot],
    ...problem.customers.map((c) => [c.id, c]),
    ...problem.stations.map((s) => [s.id, s]),
  ]);
  const vehMap = new Map(problem.vehicles.map((v) => [v.id, v]));
  const pairs = [];
  const seen = new Set();

  for (const [vid, r] of Object.entries(routesObj ?? {})) {
    const veh = vehMap.get(vid);
    if (!veh || veh.mode === 'cargo_plane' || veh.mode === 'drone') continue;
    const evs = r?.events ?? [];
    for (let i = 1; i < evs.length; i++) {
      const key = `${evs[i - 1].node_id}->${evs[i].node_id}`;
      if (!seen.has(key)) {
        seen.add(key);
        pairs.push([evs[i - 1].node_id, evs[i].node_id]);
      }
    }
  }

  const polylines = {};
  await Promise.all(
    pairs.slice(0, 24).map(async ([fromId, toId]) => {
      const a = nodeById.get(fromId);
      const b = nodeById.get(toId);
      if (!a || !b || !Number.isFinite(a.lat) || !Number.isFinite(b.lat)) return;
      try {
        const url = `${baseUrl}/route/v1/driving/${a.lon.toFixed(6)},${a.lat.toFixed(6)};${b.lon.toFixed(6)},${b.lat.toFixed(6)}?overview=simplified&geometries=geojson`;
        const resp = await fetchWithTimeout(fetchImpl, url, { method: 'GET' }, timeoutMs);
        if (!resp || !resp.ok) return;
        const data = await resp.json();
        const coords = data?.routes?.[0]?.geometry?.coordinates;
        if (Array.isArray(coords) && coords.length >= 2) {
          polylines[`${fromId}->${toId}`] = coords.map(([lon, lat]) => [round(lat, 5), round(lon, 5)]);
        }
      } catch {
        // Non-fatal fallback to straight line in map renderer
      }
    }),
  );
  return polylines;
}
