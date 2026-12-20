"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { PDFDocumentProxy, RenderTask } from "pdfjs-dist";

import { ErrorBanner, LoadingBanner } from "@/components/StatusStates";
import { ApiClientError, createApiClient } from "@/lib/api-client";
import { FRONTEND_CONFIG } from "@/lib/config";
import type { ErrorResponse } from "@/types/contracts";

interface PdfViewerProps {
  workspaceId: string;
  documentId: string;
  filename: string;
  onClose: () => void;
}

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 2.5;
const ZOOM_STEP = 0.25;
const MAX_CANVAS_PIXELS = 16_777_216; // 16 MP cap to prevent excessive canvas allocation

export function PdfViewer({
  workspaceId,
  documentId,
  filename,
  onClose,
}: PdfViewerProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pdfDocRef = useRef<PDFDocumentProxy | null>(null);
  const renderTaskRef = useRef<RenderTask | null>(null);
  const renderSeqRef = useRef(0);

  const [numPages, setNumPages] = useState(0);
  const [pageNumber, setPageNumber] = useState(1);
  const [zoom, setZoom] = useState(1.0);
  const [loading, setLoading] = useState(true);
  const [rendering, setRendering] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [structuredError, setStructuredError] = useState<ErrorResponse | null>(
    null
  );
  const [reloadKey, setReloadKey] = useState(0);

  const renderPage = useCallback(
    async (doc: PDFDocumentProxy, targetPage: number, scale: number) => {
      const renderId = ++renderSeqRef.current;
      const canvas = canvasRef.current;
      if (!canvas) return;

      if (renderTaskRef.current) {
        renderTaskRef.current.cancel();
        renderTaskRef.current = null;
      }

      setRendering(true);
      try {
        const page = await doc.getPage(targetPage);
        if (renderId !== renderSeqRef.current || pdfDocRef.current !== doc) {
          return;
        }

        const unscaledViewport = page.getViewport({ scale: 1 });
        const desiredPixels =
          unscaledViewport.width * scale * (unscaledViewport.height * scale);
        const effectiveScale =
          desiredPixels > MAX_CANVAS_PIXELS && desiredPixels > 0
            ? scale * Math.sqrt(MAX_CANVAS_PIXELS / desiredPixels)
            : scale;

        const viewport = page.getViewport({ scale: effectiveScale });
        const context = canvas.getContext("2d");
        if (!context || renderId !== renderSeqRef.current) return;

        canvas.height = Math.floor(viewport.height);
        canvas.width = Math.floor(viewport.width);

        const task = page.render({
          canvasContext: context,
          viewport,
        });
        renderTaskRef.current = task;
        await task.promise;
      } catch (err) {
        if (renderId !== renderSeqRef.current) {
          return;
        }
        if (
          err instanceof Error &&
          err.name === "RenderingCancelledException"
        ) {
          return;
        }
        setErrorMessage(
          err instanceof Error ? err.message : "Failed to render PDF page."
        );
      } finally {
        if (renderId === renderSeqRef.current) {
          setRendering(false);
        }
      }
    },
    []
  );

  useEffect(() => {
    let cancelled = false;
    let activeLoadingTask: { destroy: () => Promise<void> } | null = null;

    const loadPdf = async () => {
      setLoading(true);
      setErrorMessage(null);
      setStructuredError(null);
      setNumPages(0);
      setPageNumber(1);

      if (pdfDocRef.current) {
        await pdfDocRef.current.destroy();
        pdfDocRef.current = null;
      }

      try {
        const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
        const buffer = await client.fetchDocumentBytes(workspaceId, documentId);
        if (cancelled) return;

        const pdfjsLib = await import("pdfjs-dist");
        pdfjsLib.GlobalWorkerOptions.workerSrc = "/pdf.worker.min.mjs";

        const loadingTask = pdfjsLib.getDocument({
          data: new Uint8Array(buffer),
        });
        activeLoadingTask = loadingTask;

        const doc = await loadingTask.promise;
        if (cancelled) {
          await doc.destroy();
          return;
        }

        pdfDocRef.current = doc;
        setNumPages(doc.numPages);
        setPageNumber(1);
        setLoading(false);
        await renderPage(doc, 1, zoom);
      } catch (err) {
        if (cancelled) return;
        setLoading(false);
        if (err instanceof ApiClientError) {
          setErrorMessage(err.message);
          setStructuredError(err.errorResponse);
        } else {
          setErrorMessage(
            err instanceof Error ? err.message : "Unable to load PDF document."
          );
        }
      }
    };

    void loadPdf();

    return () => {
      cancelled = true;
      renderSeqRef.current += 1;
      if (renderTaskRef.current) {
        renderTaskRef.current.cancel();
        renderTaskRef.current = null;
      }
      if (activeLoadingTask) {
        void activeLoadingTask.destroy();
      }
      if (pdfDocRef.current) {
        void pdfDocRef.current.destroy();
        pdfDocRef.current = null;
      }
    };
    // Intentionally load PDF bytes only when workspaceId, documentId, or reloadKey changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [workspaceId, documentId, reloadKey]);

  useEffect(() => {
    const doc = pdfDocRef.current;
    if (doc && !loading && numPages > 0) {
      void renderPage(doc, pageNumber, zoom);
    }
  }, [pageNumber, zoom, loading, numPages, renderPage]);

  return (
    <div className="mt-5 rounded-lg border border-slate-200 bg-slate-50 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3">
        <div className="min-w-0">
          <h4 className="truncate text-sm font-semibold text-slate-900">
            {filename}
          </h4>
          <p className="font-mono text-[11px] text-slate-500">{documentId}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setPageNumber((p) => Math.max(1, p - 1))}
              disabled={loading || pageNumber <= 1}
              aria-label="Previous page"
              className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              Prev
            </button>
            <span className="px-2 text-xs text-slate-700" aria-live="polite">
              Page {numPages > 0 ? pageNumber : 0} of {numPages}
            </span>
            <button
              type="button"
              onClick={() => setPageNumber((p) => Math.min(numPages, p + 1))}
              disabled={loading || pageNumber >= numPages}
              aria-label="Next page"
              className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              Next
            </button>
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() =>
                setZoom((z) => Math.max(MIN_ZOOM, Number((z - ZOOM_STEP).toFixed(2))))
              }
              disabled={loading || zoom <= MIN_ZOOM}
              aria-label="Zoom out"
              className="rounded border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              -
            </button>
            <span className="w-12 text-center text-xs text-slate-700">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() =>
                setZoom((z) => Math.min(MAX_ZOOM, Number((z + ZOOM_STEP).toFixed(2))))
              }
              disabled={loading || zoom >= MAX_ZOOM}
              aria-label="Zoom in"
              className="rounded border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              +
            </button>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
          >
            Close
          </button>
        </div>
      </div>

      <div className="mt-4">
        {loading && <LoadingBanner label="Loading PDF document..." />}
        {errorMessage && (
          <div className="space-y-2">
            <ErrorBanner
              title="Unable to display PDF"
              message={errorMessage}
              error={structuredError}
            />
            <button
              type="button"
              onClick={() => setReloadKey((k) => k + 1)}
              className="rounded border border-slate-300 bg-white px-3 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              Retry PDF Load
            </button>
          </div>
        )}

        <div
          className={`mt-2 flex justify-center overflow-auto rounded border border-slate-200 bg-white p-4 ${
            loading || errorMessage ? "hidden" : ""
          }`}
        >
          <canvas
            ref={canvasRef}
            aria-label={`PDF page ${pageNumber} of ${filename}`}
            className={rendering ? "opacity-60" : "opacity-100"}
          />
        </div>
      </div>
    </div>
  );
}
