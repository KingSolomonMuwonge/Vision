/**
 * Same-origin API proxy for Cloudflare Pages.
 *
 * The browser calls /api/* on this Pages site. This function forwards the
 * original method, headers, query string, and streaming request body to the
 * existing Railway Vision API without exposing a separate browser API origin.
 */
export async function onRequest(context) {
  const { request } = context;
  const incomingUrl = new URL(request.url);
  const upstreamUrl = new URL(
    `${incomingUrl.pathname}${incomingUrl.search}`,
    "https://vision-api-production-b05ed91d.up.railway.app"
  );

  return fetch(new Request(upstreamUrl.toString(), request));
}
