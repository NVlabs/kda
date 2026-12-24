import { internalPath } from './internal-path';
import RequestForm from './request-form';

const DISCUSSION_URL =
  'https://github.com/NVlabs/kda/issues/new?title=%5Bwishlist%5D%20';
const REQUESTS_URL =
  'https://github.com/NVlabs/kda/pulls?q=is%3Apr%20base%3Awishlist';
const REPOSITORY_URL = 'https://github.com/NVlabs/kda';
const SUBMISSION_GUIDE_URL = 'https://github.com/NVlabs/kda/tree/wishlist#submit';
const FLASHINFER_TRACE_URL =
  'https://bench.flashinfer.ai/docs/flashinfer-trace';
const TECH_REPORT_URL = 'https://arxiv.org/abs/2612.38337';

const achievements = [
  {
    project: 'MUSE SPARK OKC',
    status: '1ST PLACE',
    metric: '4.42×',
    metricLabel: 'Throughput vs. stock SGLang',
    title: 'Muse Spark Open Kernel Challenge',
    benchmark: 'Our team won the serving track with KDA kernels on eight NVIDIA H200 GPUs. The 4.42× result is the median of the organizers’ three runs on held-out data.',
    links: [
      { label: 'Official standings', href: 'https://openkernelchallenge.dev/leaderboard' },
      { label: 'Winning solution', href: 'https://github.com/DongyunZou/muse-spark-h200-serving#contest-results' },
    ],
  },
  {
    project: 'MLSYS 2026',
    status: 'CONTEST',
    metric: 'Top 3',
    metricLabel: 'All three Full-Agent tracks',
    title: 'FlashInfer AI Kernel Generation Contest',
    benchmark: 'HAN Lab Kernel Mafia used KDA 0.1 to place first in MoE, second in DSA and third in GDN.',
    links: [
      { label: 'Contest standings', href: 'https://mlsys26.flashinfer.ai/' },
      { label: 'Contest solutions', href: 'https://github.com/mit-han-lab/mlsys2026-flashinfer-contest-solution/tree/afef448b7d22f3d20128e87ab9afe3e565cb5812' },
    ],
  },
  {
    project: 'SOL-BENCH',
    status: '1ST PLACE',
    metric: '#1',
    metricLabel: 'SOLExec L1',
    title: 'Databricks on SOL-Bench',
    benchmark: 'Databricks used KDA to score 0.7608 on the Single Operation track, beating the previous best of 0.7584.',
    links: [
      { label: 'Announcement on X', href: 'https://x.com/Yuchenj_UW/status/2072496816336290143' },
    ],
  },
  {
    project: 'FLASHINFER',
    status: 'BENCHMARK',
    metric: '3/3',
    metricLabel: 'Tracks with lower latency',
    title: 'KDA 0.5 vs. human winners',
    benchmark: 'In follow-up tests on NVIDIA B200, KDA 0.5 outperformed the winning human submissions in MoE, DSA and GDN.',
    links: [
      { label: 'Benchmark results', href: 'https://github.com/mit-han-lab/mlsys2026-flashinfer-contest-solution#results' },
    ],
  },
] as const;

const workflow = [
  {
    number: '01',
    title: 'Submit a request',
    copy: 'Copy the example, add your definition, workloads, and baseline, then open a pull request to wishlist. No issue is required.',
    teaser: 'request',
  },
  {
    number: '02',
    title: 'Community votes',
    copy: 'Others add a thumbs-up reaction to the pull request and contribute useful workload context.',
    teaser: 'signals',
  },
  {
    number: '03',
    title: 'KDA thinks and builds',
    copy: 'Accepted tasks enter a measured loop of analysis, generation, correctness checks, and profiling.',
    teaser: 'agents',
  },
  {
    number: '04',
    title: 'Results return',
    copy: 'We publish the strongest validated kernel with benchmarks, reproduction steps, and known limits.',
    teaser: 'results',
  },
] as const;

type WorkflowTeaserKind = (typeof workflow)[number]['teaser'];

function WorkflowTeaser({ kind }: { kind: WorkflowTeaserKind }) {
  if (kind === 'request') {
    return (
      <div className="workflow-teaser" aria-hidden="true">
        <svg viewBox="0 0 180 82" focusable="false">
          <rect className="teaser-frame" x="1" y="1" width="178" height="80" rx="10" />
          <path className="teaser-stroke" d="M22 24H154M22 41H128M22 58H104" />
          <path className="teaser-accent-stroke" d="M151 18V30M145 24H157" />
          <circle className="teaser-packet" r="4">
            <animateMotion path="M22 24H154" dur="2.8s" repeatCount="indefinite" />
          </circle>
        </svg>
      </div>
    );
  }

  if (kind === 'signals') {
    return (
      <div className="workflow-teaser" aria-hidden="true">
        <svg viewBox="0 0 180 82" focusable="false">
          <rect className="teaser-frame" x="1" y="1" width="178" height="80" rx="10" />
          <rect className="teaser-node-box" x="18" y="23" width="48" height="36" rx="6" />
          <path className="teaser-stroke teaser-dash" d="M68 41H157" />
          <circle className="teaser-signal teaser-signal-one" cx="100" cy="41" r="5" />
          <circle className="teaser-signal teaser-signal-two" cx="128" cy="41" r="5" />
          <circle className="teaser-signal teaser-signal-three" cx="156" cy="41" r="5" />
          <path className="teaser-accent-stroke" d="M35 44L42 37M42 37V49" />
          <circle className="teaser-packet" r="4">
            <animateMotion path="M157 41H68" dur="3.1s" repeatCount="indefinite" />
          </circle>
        </svg>
      </div>
    );
  }

  if (kind === 'agents') {
    return (
      <div className="workflow-teaser" aria-hidden="true">
        <svg viewBox="0 0 180 82" focusable="false">
          <rect className="teaser-frame" x="1" y="1" width="178" height="80" rx="10" />
          <circle className="teaser-orbit teaser-orbit-outer" cx="90" cy="41" r="29" />
          <circle className="teaser-orbit teaser-orbit-inner" cx="90" cy="41" r="20" />
          <circle className="teaser-core" cx="90" cy="41" r="12" />
          <text className="teaser-core-label" x="90" y="43">KDA</text>
          <g className="teaser-orbiting teaser-orbiting-one">
            <circle className="teaser-packet" cx="90" cy="12" r="4" />
          </g>
          <g className="teaser-orbiting teaser-orbiting-two">
            <circle className="teaser-packet teaser-packet-muted" cx="90" cy="21" r="3.5" />
          </g>
        </svg>
      </div>
    );
  }

  return (
    <div className="workflow-teaser" aria-hidden="true">
      <svg viewBox="0 0 180 82" focusable="false">
        <rect className="teaser-frame" x="1" y="1" width="178" height="80" rx="10" />
        <path className="teaser-stroke" d="M20 62H157" />
        <rect className="teaser-bar teaser-bar-one" x="28" y="45" width="18" height="17" rx="2" />
        <rect className="teaser-bar teaser-bar-two" x="58" y="34" width="18" height="28" rx="2" />
        <rect className="teaser-bar teaser-bar-three" x="88" y="20" width="18" height="42" rx="2" />
        <path className="teaser-accent-stroke teaser-result-line" d="M27 42L67 31L97 17L137 25" />
        <circle className="teaser-packet" r="4">
          <animateMotion path="M27 42L67 31L97 17L137 25" dur="3.2s" repeatCount="indefinite" />
        </circle>
        <circle className="teaser-result-check" cx="148" cy="26" r="13" />
        <path className="teaser-check-mark" d="M142 26L147 31L155 21" />
      </svg>
    </div>
  );
}

export default function Home() {
  return (
    <main>
      <nav className="nav shell" aria-label="Primary navigation">
        <a className="brand" href="#top" aria-label="Kernel Design Agents home">
          <span className="brand-mark" aria-hidden="true">KDA</span>
          <span>Kernel Design <b>Agents</b></span>
        </a>
        <div className="nav-links">
          <a href="#process">How it works</a>
          <a href="#achievements">Achievements</a>
          <a href="#faq">FAQ</a>
          <a href={internalPath('/blog/')}>Blog</a>
          <a href={internalPath('/docs/')}>Docs</a>
          <a className="nav-cta" href={REPOSITORY_URL}>View GitHub <span aria-hidden="true">↗</span></a>
        </div>
      </nav>

      <section className="hero shell" id="top">
        <div className="hero-copy">
          <div className="eyebrow"><span /> Agentic CUDA kernel program</div>
          <h1>Community wants,<br className="hero-title-break" /> <em>KDA provides!</em></h1>
          <div className="hero-lede">
            <p>Need a CUDA kernel for your training/inference but cannot find the experts to implement?</p>
            <p>Submit your definitions and workloads to KDA-wishlist, and KDA will automatically optimize it w/ agentic workflows!</p>
            <p className="hero-affiliation">Part of NVIDIA agentic CUDA and RSI efforts</p>
          </div>
          <div className="hero-actions">
            <a className="button button-primary" href="#submit">
              Submit a request <span aria-hidden="true">↗</span>
            </a>
            <a className="button button-quiet" href={DISCUSSION_URL}>
              Discuss an idea
            </a>
          </div>
          <p className="hero-note">Currently supporting NVIDIA B200 and B300 GPUs only.</p>
        </div>

        <div className="pipeline" aria-label="Kernel Design Agents workflow">
          <div className="pipeline-topline">
            <span>REQUEST</span>
            <span className="live"><i /> ACCEPTING</span>
          </div>
          <div className="pipeline-stage stage-input">
            <span className="stage-index">01</span>
            <div>
              <small>YOU PROVIDE</small>
              <strong>
                <a className="pipeline-link" href={FLASHINFER_TRACE_URL}>
                  FlashInfer Trace <span aria-hidden="true">↗</span>
                </a>
              </strong>
              <p>Definition · Workloads · Baseline</p>
            </div>
          </div>
          <div className="connector connector-research"><span className="connector-track" aria-hidden="true"><i /></span><small>research · generate · verify</small></div>
          <div className="pipeline-stage stage-process">
            <span className="stage-index">02</span>
            <div><small>WE RUN</small><strong>Kernel Design Agents</strong><p>Explore and benchmark candidates</p></div>
          </div>
          <div className="connector connector-select"><span className="connector-track" aria-hidden="true"><i /></span><small>select strongest candidate</small></div>
          <div className="pipeline-stage stage-output">
            <span className="stage-index">03</span>
            <div><small>YOU GET</small><strong>Validated kernel</strong><p>Code · Benchmarks · Reproduction</p></div>
            <span className="check" aria-hidden="true">✓</span>
          </div>
        </div>
      </section>

      <section className="definition-strip" aria-label="Program definition">
        <div className="shell definition-grid">
          <p><strong>CUDA kernels</strong> are foundational to the modern LLM ecosystem, but building high-performance implementations requires deep expertise.</p>
          <p><strong>KDA Wishlist</strong> is an experimental program where the KDA team uses agentic workflows to build the kernels the community needs.</p>
        </div>
      </section>

      <section className="section shell process-section" id="process">
        <div className="section-heading">
          <p className="section-label">HOW IT WORKS</p>
          <h2>From definitions<br />to implementations</h2>
        </div>
        <div className="section-intro">
          <p>
            Kernel Design Agents (KDA) are agentic CUDA systems that research, implement, verify, and iterate on performance-sensitive kernel tasks. Each request gives them a measurable contract—not just an idea.
          </p>
          <p>
            FlashInfer Trace is a standardized JSON format for describing a GPU kernel definition and its workload.
          </p>
          <div className="section-links">
            <a className="text-link" href={TECH_REPORT_URL}>Explore the KDA tech report <span aria-hidden="true">↗</span></a>
            <a className="text-link" href={FLASHINFER_TRACE_URL}>Explore the FlashInfer-Trace spec <span aria-hidden="true">↗</span></a>
            <a className="text-link" href={SUBMISSION_GUIDE_URL}>Read the submission guide <span aria-hidden="true">↗</span></a>
            <a className="text-link" href={internalPath('/docs/')}>Read the docs</a>
          </div>
        </div>
      </section>

      <section className="workflow-shell shell">
        <div className="workflow-head">
          <span>PUBLIC REQUEST LIFECYCLE</span>
          <span>GITHUB-MANAGED</span>
        </div>
        <div className="workflow-grid">
          {workflow.map(({ number, title, copy, teaser }) => (
            <article className="workflow-step" key={number}>
              <div className="step-number">{number}</div>
              <WorkflowTeaser kind={teaser} />
              <h3>{title}</h3>
              <p>{copy}</p>
            </article>
          ))}
        </div>
      </section>

      <RequestForm />

      <section className="section shell achievements-section" id="achievements">
        <p className="section-label">SELECTED ACHIEVEMENTS</p>
        <h2 className="achievements-title">Contests <span>and benchmarks</span></h2>
        <div className="achievements-grid">
          {achievements.map(({ metric, metricLabel, title, benchmark, project, status, links }, index) => (
            <article className="achievement-card" key={title}>
              <div className="achievement-card-top">
                <span>{String(index + 1).padStart(2, '0')} / {project}</span>
                <span className="achievement-status"><i /> {status}</span>
              </div>
              <div className="achievement-metric">
                <strong>{metric}</strong>
                <span>{metricLabel}</span>
              </div>
              <div className="achievement-body">
                <h3>{title}</h3>
                <p>{benchmark}</p>
              </div>
              <div className="achievement-links">
                {links.map(({ label, href }) => (
                  <a className="achievement-link" key={href} href={href}>
                    {label} <span aria-hidden="true">↗</span>
                  </a>
                ))}
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="section shell faq-section" id="faq">
        <div className="section-heading">
          <p className="section-label">GOOD TO KNOW</p>
          <h2>Before you<br />request a kernel</h2>
        </div>
        <div className="faq-list">
          <details>
            <summary>Which GPUs are supported?<span aria-hidden="true">+</span></summary>
            <p>Currently, KDA only supports NVIDIA B200 and B300 GPUs. Document one or both targets in your request README and provide reproducible workloads for each selected target.</p>
          </details>
          <details>
            <summary>Should I open a pull request or an issue?<span aria-hidden="true">+</span></summary>
            <p>Files ready? Follow the <a href={SUBMISSION_GUIDE_URL}>submission guide</a> and open a pull request to wishlist. Keep the details in your request README; the pull request description can be brief. If you need help preparing the files, <a href={DISCUSSION_URL}>discuss an idea</a> in an issue. Complete files are optional for discussions, and an issue is never required before a pull request.</p>
          </details>
          <details>
            <summary>Does a merged request mean the kernel is ready?<span aria-hidden="true">+</span></summary>
            <p>Merging a pull request adds the request to the wishlist. It does not mean optimization is complete. Follow the original pull request for progress and result links, including after it is merged.</p>
          </details>
          <details>
            <summary>How do upvotes work?<span aria-hidden="true">+</span></summary>
            <p><a href={REQUESTS_URL}>Browse requests</a>, find one you care about, and add a thumbs-up reaction to the pull request description. The list includes open and closed pull requests so merged requests remain visible. Comments are best used for new workload evidence or implementation context.</p>
          </details>
          <details>
            <summary>Will my request and results be public?<span aria-hidden="true">+</span></summary>
            <p>
              Yes—unless we agree otherwise in advance. For accepted requests, KDA may publish the submitted definitions, generated implementations, benchmarks, profiling data, and design notes. We credit submitters for their definitions and workloads. We are also collecting representative kernels and workloads to guide the development of the next generation of KDA. If your business requires private kernels, email <a href="mailto:ligengz@nvidia.com">ligengz@nvidia.com</a> to discuss a collaboration through NVIDIA Kernel Factory.
            </p>
          </details>
          <details>
            <summary>How many kernels will KDA deliver?<span aria-hidden="true">+</span></summary>
            <p>
              KDA typically delivers one to three of the most-requested kernels each week, depending on the team’s workloads. Sihao Liu and Ligeng Zhu are currently self-paying the GPU and tokens, so capacity is limited. If you have a bunch of kernels to optimize, email <a href="mailto:ligengz@nvidia.com">ligengz@nvidia.com</a> to setup an official collaboration through NVIDIA Kernel Factory.
            </p>
          </details>
          <details>
            <summary>Why might a request be returned or declined?<span aria-hidden="true">+</span></summary>
            <p>Requests may need revision when they cannot be reproduced, lack a reliable correctness reference, target unsupported hardware, are too vague for automated evaluation, or have unclear licensing.</p>
          </details>
        </div>
      </section>

      <section className="final-cta shell">
        <div>
          <p className="section-label light">YOUR BOTTLENECK, NEXT</p>
          <h2>What should<br />KDA build?</h2>
        </div>
        <div className="final-actions">
          <p>Bring the definition, real workloads, and your best-known baseline implementation.</p>
          <a className="button button-acid" href="#submit">Submit a request <span aria-hidden="true">↗</span></a>
          <a className="final-secondary" href={DISCUSSION_URL}>Discuss an idea <span aria-hidden="true">→</span></a>
          <a className="final-secondary" href={REQUESTS_URL}>Browse and upvote requests <span aria-hidden="true">→</span></a>
        </div>
      </section>

      <footer className="footer shell">
        <a className="brand" href="#top" aria-label="Kernel Design Agents home">
          <span className="brand-mark" aria-hidden="true">KDA</span>
          <span>Kernel Design <b>Agents</b></span>
        </a>
        <p>An agentic-driven CUDA project</p>
        <div>
          <a href={REPOSITORY_URL}>GitHub</a>
          <a href={internalPath('/docs/')}>Docs</a>
          <a href="https://github.com/humanfia/humanize2">Humanize</a>
        </div>
      </footer>
    </main>
  );
}
