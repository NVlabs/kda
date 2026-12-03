import type { Metadata } from 'next';
import Markdown from 'react-markdown';
import { internalPath } from '../../internal-path';
import './docs.css';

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
      <nav className="nav shell" aria-label="Primary navigation">
        <a className="brand" href={internalPath('/')} aria-label="Kernel Design Agents home">
          <span className="brand-mark" aria-hidden="true">KDA</span>
          <span>Kernel Design <b>Agents</b></span>
        </a>
        <div className="nav-links">
          <a href={internalPath('/')}>Home</a>
          <a href={internalPath('/blog/')}>Blog</a>
          <a href={internalPath('/docs/huggingface-export/')} aria-current="page">HF Kernels</a>
          <a className="nav-cta" href="https://github.com/NVlabs/kda">View GitHub</a>
        </div>
      </nav>

      <main className="docs shell">
        <div className="docs-meta">
          <a href={internalPath('/')}>KDA documentation</a>
          <a href={sourceUrl}>View Markdown on GitHub</a>
        </div>
        <article className="docs-content">
          <Markdown>{markdown}</Markdown>
        </article>
        <div className="docs-endnav">
          <a href="https://huggingface.co/docs/kernels/index">Hugging Face Kernels documentation</a>
          <a href={sourceUrl}>Edit this guide on GitHub</a>
        </div>
      </main>

      <footer className="footer shell">
        <a className="brand" href={internalPath('/')} aria-label="Kernel Design Agents home">
          <span className="brand-mark" aria-hidden="true">KDA</span>
          <span>Kernel Design <b>Agents</b></span>
        </a>
        <p>An agentic-driven CUDA project</p>
        <div>
          <a href={internalPath('/blog/')}>Blog</a>
          <a href="https://github.com/NVlabs/kda">GitHub</a>
        </div>
      </footer>
    </>
  );
}
