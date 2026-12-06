import type { Metadata } from 'next';
import { internalPath } from '../internal-path';

const siteUrl = (process.env.SITE_URL ?? 'https://nvlabs.github.io/kda').replace(/\/$/, '');
const pageUrl = `${siteUrl}/docs/`;
const title = 'Documentation | KDA';
const description = 'Guides for working with Kernel Design Agents and sharing validated kernels.';

export const metadata: Metadata = {
  title,
  description,
  alternates: { canonical: pageUrl },
  openGraph: {
    type: 'website',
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

export default function DocsIndex() {
  return (
    <>
      <header className="docs-index-header">
        <h1>Documentation</h1>
        <p>{description}</p>
      </header>
      <a className="docs-guide" href={internalPath('/docs/huggingface-export/')}>
        <h2>HF Kernels</h2>
        <p>Export a validated CuTe-DSL candidate, check the package, and publish it to Hugging Face.</p>
        <span>Read the guide</span>
      </a>
    </>
  );
}
