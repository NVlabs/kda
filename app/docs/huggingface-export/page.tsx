import type { Metadata } from 'next';
import Markdown from 'react-markdown';
import { internalPath } from '../../internal-path';

const sourceUrl = 'https://github.com/NVlabs/kda/blob/main/docs/huggingface-export.md';
const rawUrl = 'https://raw.githubusercontent.com/NVlabs/kda/main/docs/huggingface-export.md';
const siteUrl = (process.env.SITE_URL ?? 'https://nvlabs.github.io/kda').replace(/\/$/, '');
const pageUrl = `${siteUrl}/docs/huggingface-export/`;
const title = 'Hugging Face kernel export | KDA';
const description = 'Export validated CuTe-DSL candidates from Kernel Design Agents, validate the package, and publish it to Hugging Face.';

export const metadata: Metadata = {
  title,
  description,
  alternates: { canonical: pageUrl },
  openGraph: {
    type: 'article',
    url: pageUrl,
    title,
    description,
    images: [`${siteUrl}/og.png`],
  },
  twitter: {
    card: 'summary_large_image',
    title,
    description,
    images: [`${siteUrl}/og.png`],
  },
};

export default async function HuggingFaceExport() {
  // GitHub Pages renders this at build time; main remains the single source of truth.
  const response = await fetch(rawUrl, { signal: AbortSignal.timeout(15_000) });
  if (!response.ok) {
    throw new Error(`Unable to load the Hugging Face export guide: HTTP ${response.status}`);
  }
  const markdown = await response.text();
  if (!markdown.trim()) throw new Error('The Hugging Face export guide is empty');

  return (
    <>
      <div className="docs-meta">
        <nav className="docs-breadcrumb" aria-label="Breadcrumb">
          <a href={internalPath('/docs/')}>Docs</a>
          <span aria-hidden="true">/</span>
          <span aria-current="page">HF Kernels</span>
        </nav>
        <a href={sourceUrl}>View Markdown on GitHub</a>
      </div>
      <article className="docs-content">
        <Markdown>{markdown}</Markdown>
      </article>
      <div className="docs-endnav">
        <a href="https://huggingface.co/docs/kernels/index">Hugging Face Kernels documentation</a>
        <a href={sourceUrl}>Edit this guide on GitHub</a>
      </div>
    </>
  );
}
