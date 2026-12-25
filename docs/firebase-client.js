import { initializeApp, getApps, getApp } from 'https://www.gstatic.com/firebasejs/11.10.0/firebase-app.js';
import {
  getAuth,
  GoogleAuthProvider,
  onAuthStateChanged,
  signInWithPopup,
  signOut,
} from 'https://www.gstatic.com/firebasejs/11.10.0/firebase-auth.js';
import {
  getFirestore,
  initializeFirestore,
  collection,
  doc,
  getDoc,
  getDocFromServer,
  getDocs,
  setDoc,
  updateDoc,
  deleteDoc,
  addDoc,
  query,
  where,
  limit,
  serverTimestamp,
} from 'https://www.gstatic.com/firebasejs/11.10.0/firebase-firestore.js';

export const OperationType = Object.freeze({
  CREATE: 'create',
  UPDATE: 'update',
  DELETE: 'delete',
  LIST: 'list',
  GET: 'get',
  WRITE: 'write',
});

const SUPPORTED_LANGS = new Set(['en', 'ar', 'fr', 'de', 'es', 'zh']);
const ID_PATTERN = /^[a-zA-Z0-9_\-]+$/;

let _readyPromise = null;
let _signInPromise = null;
const _profilePromises = new Map();
let _app = null;
let _auth = null;
let _db = null;
let _provider = null;

function sanitizeId(value, fallback = 'custom_scenario', maxLen = 80) {
  const cleaned = String(value ?? '')
    .trim()
    .replace(/[^a-zA-Z0-9_\-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, maxLen);
  if (cleaned && ID_PATTERN.test(cleaned)) return cleaned;
  return fallback;
}

function clampFinite(value, min, max, fallback = 0) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function sanitizeLang(lang) {
  return SUPPORTED_LANGS.has(lang) ? lang : 'en';
}

export function handleFirestoreError(error, operationType, path) {
  const user = _auth?.currentUser ?? null;
  const errInfo = {
    error: error instanceof Error ? error.message : String(error),
    authInfo: {
      userId: user?.uid ?? null,
      email: user?.email ?? null,
      emailVerified: user?.emailVerified ?? null,
      isAnonymous: user?.isAnonymous ?? null,
      tenantId: user?.tenantId ?? null,
      providerInfo: (user?.providerData ?? []).map((provider) => ({
        providerId: provider.providerId,
        email: provider.email,
      })),
    },
    operationType,
    path,
  };
  console.error('Firestore Error:', JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

async function testConnection(db, attempt = 0) {
  if (typeof navigator !== 'undefined' && navigator.onLine === false) {
    return;
  }
  try {
    await getDocFromServer(doc(db, 'test', 'connection'));
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error);
    if (msg.includes('the client is offline')) {
      if (attempt < 1) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        return testConnection(db, attempt + 1);
      }
      console.error('Please check your Firebase configuration.');
    }
  }
}

export async function initFirebase() {
  if (_readyPromise) return _readyPromise;
  _readyPromise = (async () => {
    const resp = await fetch('/firebase-applet-config.json', { cache: 'no-store' });
    if (!resp.ok) {
      throw new Error(`Failed to load Firebase config (HTTP ${resp.status})`);
    }
    const cfg = await resp.json();
    if (!cfg?.projectId || !cfg?.apiKey || !cfg?.firestoreDatabaseId) {
      throw new Error('Incomplete Firebase configuration (missing projectId, apiKey, or firestoreDatabaseId).');
    }
    _app = getApps().length ? getApp() : initializeApp(cfg);
    _auth = getAuth(_app);
    try {
      _db = initializeFirestore(
        _app,
        {
          experimentalForceLongPolling: true,
          experimentalLongPollingOptions: { timeoutSeconds: 20 },
          useFetchStreams: false,
        },
        cfg.firestoreDatabaseId,
      );
    } catch (_err) {
      _db = getFirestore(_app, cfg.firestoreDatabaseId);
    }
    _provider = new GoogleAuthProvider();
    _provider.setCustomParameters({ prompt: 'select_account' });
    if (typeof window !== 'undefined') {
      testConnection(_db);
    }
    return { app: _app, auth: _auth, db: _db, provider: _provider };
  })();
  _readyPromise.catch(() => {
    _readyPromise = null;
  });
  return _readyPromise;
}

export async function watchAuth(callback) {
  const { auth } = await initFirebase();
  return onAuthStateChanged(auth, callback);
}

export async function signInWithGoogle() {
  if (_signInPromise) return _signInPromise;
  _signInPromise = (async () => {
    const { auth, provider } = await initFirebase();
    try {
      const result = await signInWithPopup(auth, provider);
      await result.user.getIdToken(true);
      return result.user;
    } finally {
      _signInPromise = null;
    }
  })();
  return _signInPromise;
}

export async function logOut() {
  _profilePromises.clear();
  const { auth } = await initFirebase();
  return signOut(auth);
}

export async function ensureUserProfile(user, preferredLang) {
  if (!user?.uid || !user?.email) return null;
  if (_profilePromises.has(user.uid)) {
    return _profilePromises.get(user.uid);
  }

  const task = (async () => {
    const { db } = await initFirebase();
    await user.getIdToken(false);
    const path = `users/${user.uid}`;
    const ref = doc(db, 'users', user.uid);
    const lang = sanitizeLang(preferredLang ?? window.NeuI18n?.getLang?.() ?? 'en');
    const displayName = String(user.displayName || user.email.split('@')[0] || 'User').trim().slice(0, 120) || 'User';
    const email = String(user.email).trim().toLowerCase().slice(0, 254);

    try {
      const snap = await getDoc(ref);
      if (!snap.exists()) {
        await setDoc(ref, {
          uid: user.uid,
          displayName,
          email,
          preferredLang: lang,
          createdAt: serverTimestamp(),
          updatedAt: serverTimestamp(),
        });
        return { uid: user.uid, displayName, email, preferredLang: lang };
      }
      const data = snap.data();
      if (data.displayName !== displayName || String(data.email || '').toLowerCase() !== email) {
        await updateDoc(ref, {
          displayName,
          email,
          preferredLang: sanitizeLang(data.preferredLang || lang),
          updatedAt: serverTimestamp(),
        });
      }
      return data;
    } catch (error) {
      handleFirestoreError(error, OperationType.WRITE, path);
    }
  })();

  _profilePromises.set(user.uid, task);
  try {
    return await task;
  } catch (err) {
    _profilePromises.delete(user.uid);
    throw err;
  }
}

export async function updateUserPreferredLang(user, lang) {
  if (!user?.uid) return;
  const { db } = await initFirebase();
  const path = `users/${user.uid}`;
  const safeLang = sanitizeLang(lang);
  try {
    await updateDoc(doc(db, 'users', user.uid), {
      preferredLang: safeLang,
      updatedAt: serverTimestamp(),
    });
  } catch (error) {
    // Profile might not exist yet during early switch; ignore non-critical sync errors silently if offline
    console.warn('Language sync skipped:', error?.message || error);
  }
}

export async function saveOptimizationRun(user, payload) {
  if (!user?.uid) throw new Error('Sign in required to save runs.');
  const { db } = await initFirebase();
  await ensureUserProfile(user);

  const path = `users/${user.uid}/runs`;
  const notesRaw = payload.notes !== undefined && payload.notes !== null ? String(payload.notes).trim().slice(0, 500) : '';
  const docData = {
    ownerId: user.uid,
    title: String(payload.title || payload.presetId || 'NOVA Route Solve').trim().slice(0, 120) || 'NOVA Route Solve',
    presetId: sanitizeId(payload.presetId, 'custom_scenario', 80),
    routingProvider: payload.routingProvider === 'osrm' ? 'osrm' : 'haversine',
    objectiveKmEq: clampFinite(payload.objectiveKmEq, 0, 10000000, 0),
    totalDistanceKm: clampFinite(payload.totalDistanceKm, 0, 10000000, 0),
    totalEnergyKwh: clampFinite(payload.totalEnergyKwh, -1000000, 10000000, 0),
    totalCo2Kg: clampFinite(payload.totalCo2Kg, 0, 100000000, 0),
    vehicleCount: Math.round(clampFinite(payload.vehicleCount, 0, 500, 0)),
    unassignedCount: Math.round(clampFinite(payload.unassignedCount, 0, 5000, 0)),
    auditFeasible: Boolean(payload.auditFeasible),
    runtimeMs: clampFinite(payload.runtimeMs, 0, 3600000, 0),
    createdAt: serverTimestamp(),
    updatedAt: serverTimestamp(),
  };
  if (notesRaw) docData.notes = notesRaw;

  try {
    const ref = await addDoc(collection(db, 'users', user.uid, 'runs'), docData);
    return { id: ref.id, ...docData };
  } catch (error) {
    handleFirestoreError(error, OperationType.CREATE, path);
  }
}

export async function listUserRuns(user, maxItems = 30) {
  if (!user?.uid) return [];
  const { db } = await initFirebase();
  const path = `users/${user.uid}/runs`;
  try {
    const q = query(
      collection(db, 'users', user.uid, 'runs'),
      where('ownerId', '==', user.uid),
      limit(Math.max(1, Math.min(50, maxItems))),
    );
    const snap = await getDocs(q);
    const items = snap.docs.map((d) => ({ id: d.id, ...d.data() }));
    items.sort((a, b) => {
      const ta = a.createdAt?.toMillis ? a.createdAt.toMillis() : 0;
      const tb = b.createdAt?.toMillis ? b.createdAt.toMillis() : 0;
      return tb - ta;
    });
    return items;
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, path);
  }
}

export async function deleteUserRun(user, runId) {
  if (!user?.uid || !runId || !ID_PATTERN.test(runId)) return;
  const { db } = await initFirebase();
  const path = `users/${user.uid}/runs/${runId}`;
  try {
    await deleteDoc(doc(db, 'users', user.uid, 'runs', runId));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, path);
  }
}
