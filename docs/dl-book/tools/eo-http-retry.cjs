'use strict';

/**
 * Per-request exponential backoff retry hook for EdgeOne CLI HTTPS API calls.
 * Loaded via NODE_OPTIONS="--require .../eo-http-retry.cjs".
 *
 * Why: GitHub Actions (overseas runners) -> EdgeOne China API gateway frequently
 * returns transient HTTP 522 / timeout on individual requests. Because `edgeone
 * makers deploy` chains 6-8 sequential HTTPS API calls without internal retries,
 * outer-command retries alone have very low end-to-end probability. Retrying
 * each idempotent API call transparently lifts end-to-end reliability to >99%.
 */

const https = require('node:https');
const { EventEmitter } = require('node:events');

const MAX_RETRIES = Number(process.env.EO_HTTP_MAX_RETRIES || 8);
const MAX_BUFFER_BYTES = 512 * 1024;
const RETRY_STATUS = new Set([429, 502, 503, 504, 522, 524]);
const RETRY_CODES = new Set([
  'ECONNRESET',
  'ETIMEDOUT',
  'ESOCKETTIMEDOUT',
  'ECONNABORTED',
  'EPIPE',
  'EAI_AGAIN',
  'ENOTFOUND',
  'EHOSTUNREACH',
  'ENETUNREACH',
]);

// Short initial backoff for Axios (15s total timer); full exponential backoff for fetch()
const AXIOS_DELAYS_MS = [400, 800, 1500, 3000, 5000, 8000, 12000, 16000];
const FETCH_DELAYS_MS = [1000, 2000, 4000, 6000, 10000, 15000, 20000, 25000];
const origRequest = https.request.bind(https);
const origFetch = typeof globalThis.fetch === 'function' ? globalThis.fetch.bind(globalThis) : null;

if (origFetch) {
  globalThis.fetch = async function wrappedFetch(input, init) {
    const urlStr = typeof input === 'string'
      ? input
      : (input && typeof input.url === 'string' ? input.url : String(input));
    const method = ((init && init.method) || (input && input.method) || 'GET').toUpperCase();
    // Skip telemetry logs & non-replayable streams (e.g. ReadableStream uploads)
    const body = init && init.body;
    const isReplayableBody =
      body === undefined ||
      body === null ||
      typeof body === 'string' ||
      Buffer.isBuffer(body) ||
      body instanceof Uint8Array ||
      body instanceof ArrayBuffer ||
      body instanceof URLSearchParams;
    if (urlStr.includes('.cls.tencentcs.com') || !isReplayableBody) {
      return origFetch(input, init);
    }

    let lastErr = null;
    for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
      try {
        const res = await origFetch(input, init);
        if (!RETRY_STATUS.has(res.status) || attempt >= MAX_RETRIES) {
          return res;
        }
        try { await res.arrayBuffer(); } catch (_) {}
        const base = FETCH_DELAYS_MS[Math.min(attempt, FETCH_DELAYS_MS.length - 1)];
        const delay = base + Math.floor(Math.random() * 1000);
        process.stderr.write(
          `[eo-fetch-retry] ${method} ${urlStr} failed (HTTP ${res.status}); retry ${attempt + 1}/${MAX_RETRIES} in ${delay}ms\n`
        );
        await new Promise((r) => setTimeout(r, delay));
      } catch (err) {
        lastErr = err;
        const msg = String((err && err.message) || '').toLowerCase();
        const retryable =
          isRetryableError(err) ||
          isRetryableError(err && err.cause) ||
          msg.includes('fetch failed');
        if (!retryable || attempt >= MAX_RETRIES) {
          throw err;
        }
        const base = FETCH_DELAYS_MS[Math.min(attempt, FETCH_DELAYS_MS.length - 1)];
        const delay = base + Math.floor(Math.random() * 1000);
        process.stderr.write(
          `[eo-fetch-retry] ${method} ${urlStr} failed (${(err && err.message) || err}); retry ${attempt + 1}/${MAX_RETRIES} in ${delay}ms\n`
        );
        await new Promise((r) => setTimeout(r, delay));
      }
    }
    throw lastErr;
  };
}

function parseArgs(args) {
  let url = null;
  let options = {};
  let cb = null;
  if (typeof args[0] === 'string' || args[0] instanceof URL) {
    url = args[0];
    if (typeof args[1] === 'function') {
      cb = args[1];
    } else if (args[1] && typeof args[1] === 'object') {
      options = { ...args[1] };
      if (typeof args[2] === 'function') cb = args[2];
    }
  } else if (args[0] && typeof args[0] === 'object') {
    options = { ...args[0] };
    if (typeof args[1] === 'function') cb = args[1];
  }
  return { url, options, cb };
}

function getHeaderCaseInsensitive(headers, name) {
  if (!headers) return undefined;
  const target = name.toLowerCase();
  for (const k of Object.keys(headers)) {
    if (k.toLowerCase() === target) return headers[k];
  }
  return undefined;
}

function isRetryableError(err) {
  if (!err) return false;
  if (err.code && RETRY_CODES.has(err.code)) return true;
  const msg = String(err.message || '').toLowerCase();
  return msg.includes('socket hang up') || msg.includes('timeout') || msg.includes('522');
}

function describeTarget(url, options) {
  const method = (options && options.method) || 'GET';
  let host = (options && (options.hostname || options.host)) || '';
  let path = (options && options.path) || '';
  if (url) {
    try {
      const u = url instanceof URL ? url : new URL(url);
      host = host || u.hostname;
      path = path || u.pathname;
    } catch (_) {}
  }
  return `${method} ${host}${path}`;
}

function shouldBypass(url, options) {
  const target = describeTarget(url, options);
  // Skip telemetry logs & large binary COS uploads (>512KB)
  if (target.includes('.cls.tencentcs.com')) return true;
  const cl = Number(getHeaderCaseInsensitive(options.headers, 'content-length'));
  if (Number.isFinite(cl) && cl > MAX_BUFFER_BYTES) return true;
  if ((options.method || '').toUpperCase() === 'PUT' && target.includes('.myqcloud.com')) return true;
  return false;
}

function wrappedHttpsRequest(...args) {
  const { url, options, cb } = parseArgs(args);
  if (shouldBypass(url, options)) {
    return origRequest(...args);
  }

  const proxy = new EventEmitter();
  const headers = { ...(options.headers || {}) };
  options.headers = headers;

  const chunks = [];
  let totalBytes = 0;
  let ended = false;
  let destroyed = false;
  let finished = false;
  let currentReq = null;
  let retryTimer = null;
  let timeoutMs = typeof options.timeout === 'number' ? options.timeout : 0;
  const timeoutListeners = [];
  let noDelayArgs = null;
  let keepAliveArgs = null;

  proxy.writableEnded = false;
  proxy.finished = false;
  proxy.destroyed = false;
  proxy.reusedSocket = false;
  proxy.path = options.path || (url ? String(url) : '/');

  if (cb) proxy.once('response', cb);

  proxy.setHeader = (name, val) => { headers[name] = val; };
  proxy.getHeader = (name) => getHeaderCaseInsensitive(headers, name);
  proxy.getHeaders = () => ({ ...headers });
  proxy.hasHeader = (name) => getHeaderCaseInsensitive(headers, name) !== undefined;
  proxy.removeHeader = (name) => {
    const t = name.toLowerCase();
    for (const k of Object.keys(headers)) {
      if (k.toLowerCase() === t) delete headers[k];
    }
  };
  proxy.flushHeaders = () => {};
  proxy.setNoDelay = (...a) => { noDelayArgs = a; if (currentReq) currentReq.setNoDelay(...a); };
  proxy.setSocketKeepAlive = (...a) => { keepAliveArgs = a; if (currentReq) currentReq.setSocketKeepAlive(...a); };
  proxy.setTimeout = (ms, fn) => {
    timeoutMs = ms;
    if (typeof fn === 'function') timeoutListeners.push(fn);
    return proxy;
  };
  proxy.write = (chunk, encoding, callback) => {
    if (typeof encoding === 'function') { callback = encoding; encoding = undefined; }
    if (chunk !== undefined && chunk !== null) {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk), encoding);
      chunks.push(buf);
      totalBytes += buf.length;
    }
    if (typeof callback === 'function') process.nextTick(callback);
    return true;
  };
  proxy.abort = () => proxy.destroy();
  proxy.destroy = (err) => {
    if (destroyed) return proxy;
    destroyed = true;
    proxy.destroyed = true;
    if (retryTimer) { clearTimeout(retryTimer); retryTimer = null; }
    if (currentReq) { try { currentReq.destroy(err); } catch (_) {} }
    if (err && !finished) {
      finished = true;
      process.nextTick(() => proxy.emit('error', err));
    }
    return proxy;
  };

  function sendAttempt(attempt) {
    if (destroyed || finished) return;
    const reqOpts = { ...options, headers: { ...headers } };
    delete reqOpts.timeout;
    const realArgs = url ? [url, reqOpts] : [reqOpts];
    const req = origRequest(...realArgs);
    currentReq = req;
    proxy.socket = req.socket;

    let attemptDone = false;
    let attemptTimer = null;
    const clearAttemptTimer = () => {
      if (attemptTimer) { clearTimeout(attemptTimer); attemptTimer = null; }
    };

    const scheduleRetry = (reason, fallbackErr, fallbackRes) => {
      if (attemptDone || destroyed || finished) return;
      attemptDone = true;
      clearAttemptTimer();
      if (attempt < MAX_RETRIES && totalBytes <= MAX_BUFFER_BYTES) {
        if (fallbackRes) { try { fallbackRes.resume(); } catch (_) {} }
        try { req.destroy(); } catch (_) {}
        const base = AXIOS_DELAYS_MS[Math.min(attempt, AXIOS_DELAYS_MS.length - 1)];
        const delay = base + Math.floor(Math.random() * 400);
        process.stderr.write(
          `[eo-http-retry] ${describeTarget(url, options)} failed (${reason}); retry ${attempt + 1}/${MAX_RETRIES} in ${delay}ms\n`
        );
        retryTimer = setTimeout(() => {
          retryTimer = null;
          sendAttempt(attempt + 1);
        }, delay);
      } else {
        finished = true;
        if (fallbackRes) {
          proxy.res = fallbackRes;
          proxy.emit('response', fallbackRes);
        } else if (fallbackErr) {
          proxy.emit('error', fallbackErr);
        } else {
          for (const fn of timeoutListeners) fn();
          proxy.emit('timeout');
        }
      }
    };

    if (noDelayArgs) req.setNoDelay(...noDelayArgs);
    if (keepAliveArgs) req.setSocketKeepAlive(...keepAliveArgs);

    const effectiveTimeout = timeoutMs > 0 ? timeoutMs : 15000;
    attemptTimer = setTimeout(() => {
      const err = new Error(`Request attempt timed out after ${effectiveTimeout}ms`);
      err.code = 'ETIMEDOUT';
      scheduleRetry(`timeout ${effectiveTimeout}ms`, err, null);
    }, effectiveTimeout);

    req.on('socket', (sock) => {
      proxy.socket = sock;
      if (attempt === 0) proxy.emit('socket', sock);
    });

    req.on('response', (res) => {
      if (attemptDone || destroyed || finished) {
        try { res.resume(); } catch (_) {}
        return;
      }
      if (RETRY_STATUS.has(res.statusCode)) {
        scheduleRetry(`HTTP ${res.statusCode}`, null, res);
        return;
      }
      attemptDone = true;
      finished = true;
      clearAttemptTimer();
      proxy.res = res;
      proxy.emit('response', res);
      res.once('close', () => proxy.emit('close'));
    });

    req.on('error', (err) => {
      if (attemptDone || destroyed || finished) return;
      if (isRetryableError(err)) {
        scheduleRetry(err.code || err.message, err, null);
      } else {
        attemptDone = true;
        finished = true;
        clearAttemptTimer();
        proxy.emit('error', err);
      }
    });

    if (chunks.length > 0) {
      req.end(Buffer.concat(chunks));
    } else {
      req.end();
    }
  }

  proxy.end = (chunk, encoding, callback) => {
    if (typeof chunk === 'function') { callback = chunk; chunk = undefined; encoding = undefined; }
    else if (typeof encoding === 'function') { callback = encoding; encoding = undefined; }
    if (chunk !== undefined && chunk !== null) proxy.write(chunk, encoding);
    if (ended) return proxy;
    ended = true;
    proxy.writableEnded = true;
    proxy.finished = true;
    if (typeof callback === 'function') process.nextTick(callback);
    sendAttempt(0);
    return proxy;
  };

  return proxy;
}

https.request = wrappedHttpsRequest;
https.get = function wrappedHttpsGet(...args) {
  const req = wrappedHttpsRequest(...args);
  req.end();
  return req;
};
