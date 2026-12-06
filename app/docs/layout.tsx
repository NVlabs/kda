import { internalPath } from '../internal-path';
import './docs.css';

export default function DocsLayout({ children }: Readonly<{ children: React.ReactNode }>) {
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
          <a href={internalPath('/docs/')} aria-current="location">Docs</a>
          <a className="nav-cta" href="https://github.com/NVlabs/kda">View GitHub</a>
        </div>
      </nav>

      <main className="docs shell">{children}</main>

      <footer className="footer shell">
        <a className="brand" href={internalPath('/')} aria-label="Kernel Design Agents home">
          <span className="brand-mark" aria-hidden="true">KDA</span>
          <span>Kernel Design <b>Agents</b></span>
        </a>
        <p>An agentic-driven CUDA project</p>
        <div>
          <a href={internalPath('/docs/')}>Docs</a>
          <a href={internalPath('/blog/')}>Blog</a>
          <a href="https://github.com/NVlabs/kda">GitHub</a>
        </div>
      </footer>
    </>
  );
}
