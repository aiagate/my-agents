let registrationPromise: Promise<ServiceWorkerRegistration | null> | null = null;

export function registerServiceWorker(): Promise<ServiceWorkerRegistration | null> {
  if (typeof window === "undefined" || !("serviceWorker" in navigator)) {
    return Promise.resolve(null);
  }
  if (!registrationPromise) {
    registrationPromise = navigator.serviceWorker
      .register("/pwa/sw.js", { scope: "/pwa/" })
      .catch(() => null);
  }
  return registrationPromise;
}

/**
 * Returns the active ServiceWorkerRegistration for wiring PushManager.subscribe() later.
 */
export async function getServiceWorkerRegistration(): Promise<ServiceWorkerRegistration | null> {
  const registered = await registerServiceWorker();
  if (registered) {
    return registered;
  }
  if (typeof navigator === "undefined" || !("serviceWorker" in navigator)) {
    return null;
  }
  try {
    return (await navigator.serviceWorker.getRegistration("/pwa/")) ?? null;
  } catch {
    return null;
  }
}
