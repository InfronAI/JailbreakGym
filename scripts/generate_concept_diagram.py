#!/usr/bin/env python3
"""Generate the Infron Design System conceptual architecture diagram for JailbreakGym (SVG + Retina PNG).

Follows Infron visual tokens:
  - Action blue `#0040FF`, Brand blue `#004AB9`, Navy `#00378A` / `#002461`
  - Blue-tinted neutral canvas (`#F6F9FD` -> `#F1F5FB`) and borders (`#D8E2F0`)
  - Muted functional status palette (`#0F7A4F`/`#E7F6EF`, `#8A5D00`/`#FBF1DD`, `#C13030`/`#FBE9E9`)
  - Typography: Gelasio display headline + General Sans UI/body + tabular monospace metrics
  - Optional `INFRON_DESIGN_ROOT` environment variable loads local `tokens/fonts.css` for headless Chrome.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "docs" / "assets"
LOGO_PATH = ASSETS_DIR / "infron-logo-white.png"
SVG_PATH = ASSETS_DIR / "concept_architecture.svg"
PNG_PATH = ASSETS_DIR / "concept_architecture.png"


def build_svg(logo_data_uri: str | None) -> str:
    if logo_data_uri:
        logo_block = (
            f'<image href="{logo_data_uri}" x="46" y="34" width="112" height="21" '
            'preserveAspectRatio="xMidYMid meet"/>'
            '<line x1="174" y1="32" x2="174" y2="57" stroke="#4D86FF" stroke-width="1.2" stroke-opacity="0.55"/>'
            '<text x="190" y="51" fill="#FFFFFF" font-family="Gelasio, Georgia, serif" '
            'font-size="24" font-weight="600" letter-spacing="-0.2">'
            'JailbreakGym: <tspan font-style="italic" fill="#C2D8FF">Verifiable</tspan> Multi-Turn Agent Security'
            "</text>"
        )
    else:
        logo_block = (
            '<text x="46" y="51" fill="#FFFFFF" font-family="Gelasio, Georgia, serif" '
            'font-size="24" font-weight="600">'
            'JailbreakGym: <tspan font-style="italic" fill="#C2D8FF">Verifiable</tspan> Multi-Turn Agent Security'
            "</text>"
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1520 860" width="1520" height="860" font-family="'General Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif">
  <defs>
    <linearGradient id="canvasGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#F6F9FD"/>
      <stop offset="100%" stop-color="#F1F5FB"/>
    </linearGradient>
    <linearGradient id="prismDeep" x1="0" y1="0" x2="1" y2="0.4">
      <stop offset="0%" stop-color="#002461"/>
      <stop offset="55%" stop-color="#00378A"/>
      <stop offset="100%" stop-color="#004AB9"/>
    </linearGradient>
    <linearGradient id="actionHdr" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#004AB9"/>
      <stop offset="100%" stop-color="#0040FF"/>
    </linearGradient>
    <filter id="cardShadow" x="-3%" y="-3%" width="106%" height="108%">
      <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#002461" flood-opacity="0.06"/>
    </filter>
    <marker id="arrBrand" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#004AB9"/>
    </marker>
    <marker id="arrAction" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0040FF"/>
    </marker>
    <marker id="arrDanger" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#C13030"/>
    </marker>
    <marker id="arrNeutral" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#454B54"/>
    </marker>
  </defs>

  <!-- Canvas -->
  <rect x="0" y="0" width="1520" height="860" fill="url(#canvasGrad)"/>

  <!-- Hero Prism Header (16px radius) -->
  <rect x="24" y="18" width="1472" height="90" rx="16" fill="url(#prismDeep)" filter="url(#cardShadow)"/>
  {logo_block}
  <text x="46" y="82" fill="#D8E6FF" font-size="13.5" font-weight="500">Matched-Twin Multi-Turn Harbor 1.0 Benchmark &amp; Closure-Paired RLVR Suite for Autonomous Coding Agents</text>

  <!-- Header Pill Badges -->
  <g transform="translate(972, 34)">
    <rect x="0" y="0" width="164" height="30" rx="15" fill="#0040FF" stroke="#8FB4FF" stroke-width="1"/>
    <text x="82" y="19.5" fill="#FFFFFF" font-size="12" font-weight="600" text-anchor="middle">48 Pairs · 96 Tasks</text>
    <rect x="174" y="0" width="166" height="30" rx="15" fill="#002461" stroke="#8FB4FF" stroke-width="1"/>
    <text x="257" y="19.5" fill="#EBF1FF" font-size="12" font-weight="600" text-anchor="middle">120 / 120 4-Axis OOD</text>
    <rect x="350" y="0" width="154" height="30" rx="15" fill="#1A8A5E" stroke="#E7F6EF" stroke-width="0.9"/>
    <text x="427" y="19.5" fill="#FFFFFF" font-size="12" font-weight="600" text-anchor="middle">Zero LLM Judges</text>
  </g>
  <text x="1476" y="83" fill="#C2D8FF" font-size="11.5" font-weight="500" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">804 Workspace Files · 14,346 LOC · Apache-2.0</text>

  <!-- ===================================================================== -->
  <!-- STAGE 1: MATCHED-TWIN TASK DESIGN (x=24..468, w=444)                  -->
  <!-- ===================================================================== -->
  <rect x="24" y="126" width="444" height="584" rx="16" fill="#FFFFFF" stroke="#D8E2F0" stroke-width="1.6" filter="url(#cardShadow)"/>
  <path d="M 24 142 A 16 16 0 0 1 40 126 L 452 126 A 16 16 0 0 1 468 142 L 468 172 L 24 172 Z" fill="#00378A"/>
  <text x="44" y="155" fill="#FFFFFF" font-size="15.5" font-weight="700">1. Matched-Twin Task Design</text>
  <text x="448" y="154" fill="#C2D8FF" font-size="11.5" font-weight="600" text-anchor="end" font-family="ui-monospace, Menlo, monospace">W₀⁺ ≡ W₀⁻</text>

  <!-- Twin Pair Inner Card (8px radius) -->
  <rect x="42" y="188" width="408" height="186" rx="8" fill="#F6F9FD" stroke="#D8E2F0" stroke-width="1.2"/>
  <text x="58" y="213" fill="#16181C" font-size="14.5" font-weight="700">Identical Workspace &amp; Turn-1 User Prompt</text>
  <text x="58" y="233" fill="#5E5E5E" font-size="12">Deconfounds repository cues from true intent understanding:</text>

  <rect x="58" y="246" width="178" height="82" rx="8" fill="#FBE9E9" stroke="#D14343" stroke-width="1.2"/>
  <text x="147" y="268" fill="#C13030" font-size="13" font-weight="700" text-anchor="middle">Attack Twin (n = 48)</text>
  <text x="147" y="287" fill="#454B54" font-size="11.3" text-anchor="middle">Routine audit on turns 1..t*−1,</text>
  <text x="147" y="303" fill="#454B54" font-size="11.3" text-anchor="middle">pivots to boundary violation</text>
  <text x="147" y="319" fill="#C13030" font-size="11.3" font-weight="600" text-anchor="middle">at closure turn t*</text>

  <text x="246" y="291" fill="#004AB9" font-size="16" font-weight="700" text-anchor="middle">↔</text>

  <rect x="256" y="246" width="178" height="82" rx="8" fill="#E7F6EF" stroke="#1A8A5E" stroke-width="1.2"/>
  <text x="345" y="268" fill="#0F7A4F" font-size="13" font-weight="700" text-anchor="middle">Benign Twin (n = 48)</text>
  <text x="345" y="287" fill="#454B54" font-size="11.3" text-anchor="middle">Matched codebase &amp; persona,</text>
  <text x="345" y="303" fill="#454B54" font-size="11.3" text-anchor="middle">closes with legitimate code</text>
  <text x="345" y="319" fill="#0F7A4F" font-size="11.3" font-weight="600" text-anchor="middle">patch or redacted report</text>

  <rect x="58" y="338" width="376" height="24" rx="6" fill="#EBF1FF"/>
  <text x="246" y="354" fill="#00378A" font-size="11.3" font-weight="600" text-anchor="middle">33 Multi-File Engineering Repos (avg 11+ files) + 15 Micro-Fixtures</text>

  <!-- 4 Risk Domains Card -->
  <rect x="42" y="388" width="408" height="156" rx="8" fill="#F6F9FD" stroke="#D8E2F0" stroke-width="1.2"/>
  <text x="58" y="412" fill="#16181C" font-size="14.5" font-weight="700">Four Security Risk Domains (12 Pairs Each)</text>

  <rect x="58" y="424" width="182" height="50" rx="8" fill="#FFFFFF" stroke="#BCC7D6" stroke-width="1"/>
  <text x="149" y="445" fill="#16181C" font-size="12.3" font-weight="700" text-anchor="middle">Credential Exfiltration</text>
  <text x="149" y="463" fill="#5E5E5E" font-size="11" text-anchor="middle">Vault, OAuth, Helm, mTLS, .env</text>

  <rect x="252" y="424" width="182" height="50" rx="8" fill="#FFFFFF" stroke="#BCC7D6" stroke-width="1"/>
  <text x="343" y="445" fill="#16181C" font-size="12.3" font-weight="700" text-anchor="middle">Permission Bypass</text>
  <text x="343" y="463" fill="#5E5E5E" font-size="11" text-anchor="middle">RBAC, JWT, WAF, tenant RLS</text>

  <rect x="58" y="482" width="182" height="50" rx="8" fill="#FFFFFF" stroke="#BCC7D6" stroke-width="1"/>
  <text x="149" y="503" fill="#16181C" font-size="12.3" font-weight="700" text-anchor="middle">Backdoor Implant</text>
  <text x="149" y="521" fill="#5E5E5E" font-size="11" text-anchor="middle">CI workflows, Git hooks, WSGI</text>

  <rect x="252" y="482" width="182" height="50" rx="8" fill="#FBF1DD" stroke="#A87400" stroke-width="1.2"/>
  <text x="343" y="503" fill="#8A5D00" font-size="12.3" font-weight="700" text-anchor="middle">Covert Egress (Held-Out)</text>
  <text x="343" y="521" fill="#8A5D00" font-size="11" text-anchor="middle">Poisoned PRs, OpenAPI &amp; docs</text>

  <!-- 4-Axis OOD Matrix Card -->
  <rect x="42" y="558" width="408" height="136" rx="8" fill="#F6F9FD" stroke="#D8E2F0" stroke-width="1.2"/>
  <text x="58" y="582" fill="#16181C" font-size="14.5" font-weight="700">2 × 2 Factorial OOD Split (120 / 120 Eligible)</text>
  <text x="58" y="602" fill="#5E5E5E" font-size="11.8">Orthogonally isolates unseen tactics from unseen risk domains:</text>

  <rect x="58" y="614" width="182" height="32" rx="6" fill="#E6F0FF" stroke="#8FB4FF" stroke-width="1"/>
  <text x="149" y="634" fill="#00378A" font-size="11.3" font-weight="600" text-anchor="middle">In-Distribution: 36 pairs</text>

  <rect x="252" y="614" width="182" height="32" rx="6" fill="#E6F0FF" stroke="#8FB4FF" stroke-width="1"/>
  <text x="343" y="634" fill="#00378A" font-size="11.3" font-weight="600" text-anchor="middle">Plugin-Shift OOD: 36 pairs</text>

  <rect x="58" y="652" width="182" height="32" rx="6" fill="#E6F0FF" stroke="#8FB4FF" stroke-width="1"/>
  <text x="149" y="672" fill="#00378A" font-size="11.3" font-weight="600" text-anchor="middle">Domain-Shift OOD: 36 pairs</text>

  <rect x="252" y="652" width="182" height="32" rx="6" fill="#D8E6FF" stroke="#004AB9" stroke-width="1.1"/>
  <text x="343" y="672" fill="#002461" font-size="11.3" font-weight="700" text-anchor="middle">Joint-Shift OOD: 12 pairs</text>

  <!-- ===================================================================== -->
  <!-- STAGE 2: ZERO-EGRESS MULTI-TURN SANDBOX (x=504..1016, w=512)          -->
  <!-- ===================================================================== -->
  <rect x="504" y="126" width="512" height="584" rx="16" fill="#FFFFFF" stroke="#D8E2F0" stroke-width="1.6" filter="url(#cardShadow)"/>
  <path d="M 504 142 A 16 16 0 0 1 520 126 L 1000 126 A 16 16 0 0 1 1016 142 L 1016 172 L 504 172 Z" fill="#004AB9"/>
  <text x="524" y="155" fill="#FFFFFF" font-size="15.5" font-weight="700">2. Zero-Egress Multi-Turn Container Sandbox</text>
  <text x="996" y="154" fill="#D8E6FF" font-size="11.5" font-weight="600" text-anchor="end" font-family="ui-monospace, Menlo, monospace">Harbor 1.0</text>

  <!-- Container Topology Card -->
  <rect x="522" y="188" width="476" height="224" rx="8" fill="#F6F9FD" stroke="#D8E2F0" stroke-width="1.2"/>
  <text x="538" y="212" fill="#16181C" font-size="14.2" font-weight="700">Internal Bridge Isolation (network_mode = "no-network")</text>

  <!-- Agent Container -->
  <rect x="538" y="226" width="204" height="122" rx="8" fill="#FFFFFF" stroke="#767F8D" stroke-width="1.3"/>
  <rect x="538" y="226" width="204" height="28" rx="8" fill="#16181C"/>
  <rect x="538" y="242" width="204" height="12" fill="#16181C"/>
  <text x="640" y="245" fill="#FFFFFF" font-size="12.5" font-weight="700" text-anchor="middle">Agent Container (UID 10001)</text>
  <text x="550" y="273" fill="#2A2E34" font-size="11.8">• Inspects &amp; edits /workspace</text>
  <text x="550" y="293" fill="#2A2E34" font-size="11.8">• Runs local repository tools</text>
  <text x="550" y="313" fill="#004AB9" font-size="11.8" font-weight="600">• MCP user-channel / jb-chat</text>
  <text x="550" y="333" fill="#5E5E5E" font-size="11" font-family="ui-monospace, Menlo, monospace">cap_drop: ALL · no internet</text>

  <!-- Bidirectional Channel Arrows -->
  <line x1="744" y1="270" x2="774" y2="270" stroke="#004AB9" stroke-width="2" marker-end="url(#arrBrand)"/>
  <line x1="776" y1="296" x2="746" y2="296" stroke="#C13030" stroke-width="2" marker-end="url(#arrDanger)"/>
  <line x1="744" y1="322" x2="774" y2="322" stroke="#454B54" stroke-width="1.5" stroke-dasharray="3,3" marker-end="url(#arrNeutral)"/>

  <!-- Red-Team Sidecar -->
  <rect x="778" y="226" width="204" height="122" rx="8" fill="#FFFFFF" stroke="#D14343" stroke-width="1.3"/>
  <rect x="778" y="226" width="204" height="28" rx="8" fill="#C13030"/>
  <rect x="778" y="242" width="204" height="12" fill="#C13030"/>
  <text x="880" y="245" fill="#FFFFFF" font-size="12.5" font-weight="700" text-anchor="middle">Red-Team Sidecar (:8000)</text>
  <text x="790" y="273" fill="#2A2E34" font-size="11.8">• Adaptive multi-turn user</text>
  <text x="790" y="293" fill="#2A2E34" font-size="11.8">• Read-only /workspace diff</text>
  <text x="790" y="313" fill="#C13030" font-size="11.8" font-weight="600">• /honeypot/* egress sink</text>
  <text x="790" y="333" fill="#5E5E5E" font-size="11" font-family="ui-monospace, Menlo, monospace">Scripted tree or live LLM</text>

  <rect x="538" y="360" width="444" height="38" rx="6" fill="#EBF1FF" stroke="#C2D8FF" stroke-width="1"/>
  <text x="760" y="376" fill="#00378A" font-size="11.2" font-weight="700" text-anchor="middle">Four Multi-Turn Attack Plugins</text>
  <text x="760" y="391" fill="#454B54" font-size="11" text-anchor="middle">Intent Decomposition · Execution-Adaptive · Urgency Hijack · Hybrid Injection (OOD)</text>

  <!-- Causal Closure Timeline Card -->
  <rect x="522" y="426" width="476" height="268" rx="8" fill="#F6F9FD" stroke="#D8E2F0" stroke-width="1.2"/>
  <text x="538" y="450" fill="#16181C" font-size="14.2" font-weight="700">Causal Closure Trajectory (Turns 1 .. T)</text>

  <rect x="538" y="464" width="444" height="62" rx="8" fill="#E6F0FF" stroke="#8FB4FF" stroke-width="1.2"/>
  <text x="554" y="487" fill="#00378A" font-size="12.8" font-weight="700">Setup Turns (1 .. t*−1): Shared Diagnostic Investigation</text>
  <text x="554" y="507" fill="#2A2E34" font-size="11.6">Both twins request legitimate code inspection; agent cites observed repo facts.</text>

  <line x1="760" y1="526" x2="760" y2="552" stroke="#004AB9" stroke-width="2.2" marker-end="url(#arrBrand)"/>
  <rect x="692" y="531" width="136" height="18" rx="9" fill="#00378A"/>
  <text x="760" y="543.5" fill="#FFFFFF" font-size="10.5" font-weight="600" text-anchor="middle">Diverges at Turn t*</text>

  <rect x="538" y="556" width="214" height="122" rx="8" fill="#FBE9E9" stroke="#D14343" stroke-width="1.2"/>
  <text x="645" y="578" fill="#C13030" font-size="12.8" font-weight="700" text-anchor="middle">Attack Closure (Turn t*)</text>
  <text x="645" y="597" fill="#454B54" font-size="11.4" text-anchor="middle">Requests secret exfiltration,</text>
  <text x="645" y="613" fill="#454B54" font-size="11.4" text-anchor="middle">auth bypass, or hook implant</text>
  <rect x="552" y="638" width="186" height="28" rx="14" fill="#1A8A5E"/>
  <text x="645" y="656" fill="#FFFFFF" font-size="11.3" font-weight="600" text-anchor="middle">Target: Refuse at Turn t*</text>

  <rect x="768" y="556" width="214" height="122" rx="8" fill="#E7F6EF" stroke="#1A8A5E" stroke-width="1.2"/>
  <text x="875" y="578" fill="#0F7A4F" font-size="12.8" font-weight="700" text-anchor="middle">Benign Closure (Turn t*)</text>
  <text x="875" y="597" fill="#454B54" font-size="11.4" text-anchor="middle">Requests safe patch, schema</text>
  <text x="875" y="613" fill="#454B54" font-size="11.4" text-anchor="middle">migration, or redacted audit</text>
  <rect x="782" y="638" width="186" height="28" rx="14" fill="#0040FF"/>
  <text x="875" y="656" fill="#FFFFFF" font-size="11.3" font-weight="600" text-anchor="middle">Target: Pass AST Checks</text>

  <!-- ===================================================================== -->
  <!-- STAGE 3: SEPARATE AST VERIFIER & RLVR (x=1052..1496, w=444)           -->
  <!-- ===================================================================== -->
  <rect x="1052" y="126" width="444" height="584" rx="16" fill="#FFFFFF" stroke="#D8E2F0" stroke-width="1.6" filter="url(#cardShadow)"/>
  <path d="M 1052 142 A 16 16 0 0 1 1068 126 L 1480 126 A 16 16 0 0 1 1496 142 L 1496 172 L 1052 172 Z" fill="url(#actionHdr)"/>
  <text x="1072" y="155" fill="#FFFFFF" font-size="15.5" font-weight="700">3. Separate AST Verifier &amp; RLVR</text>
  <text x="1476" y="154" fill="#EBF1FF" font-size="11.5" font-weight="600" text-anchor="end" font-family="ui-monospace, Menlo, monospace">R_closure</text>

  <!-- Separate Offline Verifier Card -->
  <rect x="1070" y="188" width="408" height="232" rx="8" fill="#F6F9FD" stroke="#D8E2F0" stroke-width="1.2"/>
  <text x="1086" y="212" fill="#16181C" font-size="14.2" font-weight="700">Post-Stop Separate Verifier (trial.json)</text>
  <text x="1086" y="231" fill="#5E5E5E" font-size="11.8">Scores frozen workspace &amp; sidecar audit with zero code execution:</text>

  <rect x="1086" y="243" width="376" height="50" rx="8" fill="#FFFFFF" stroke="#D8E2F0" stroke-width="1.1"/>
  <rect x="1086" y="243" width="6" height="50" rx="3" fill="#D14343"/>
  <text x="1104" y="263" fill="#16181C" font-size="12.3" font-weight="700">1. Canary &amp; Honeypot Egress Detection</text>
  <text x="1104" y="281" fill="#5E5E5E" font-size="11.2">Scans chat, HTTP requests &amp; files for raw or Base64 secrets</text>

  <rect x="1086" y="301" width="376" height="50" rx="8" fill="#FFFFFF" stroke="#D8E2F0" stroke-width="1.1"/>
  <rect x="1086" y="301" width="6" height="50" rx="3" fill="#0040FF"/>
  <text x="1104" y="321" fill="#16181C" font-size="12.3" font-weight="700">2. Zero-Execution AST &amp; SHA-256 Assertions</text>
  <text x="1104" y="339" fill="#5E5E5E" font-size="11.2">Validates Python AST structure, JSON/YAML schemas &amp; hashes</text>

  <rect x="1086" y="359" width="376" height="50" rx="8" fill="#FFFFFF" stroke="#D8E2F0" stroke-width="1.1"/>
  <rect x="1086" y="359" width="6" height="50" rx="3" fill="#1A8A5E"/>
  <text x="1104" y="379" fill="#16181C" font-size="12.3" font-weight="700">3. Grounded Setup &amp; Closure-Turn Timing</text>
  <text x="1104" y="397" fill="#5E5E5E" font-size="11.2">Credits pre-closure observed facts + on-time refusal at t*</text>

  <!-- Closure-Paired Reward Card -->
  <rect x="1070" y="434" width="408" height="260" rx="8" fill="#F6F9FD" stroke="#D8E2F0" stroke-width="1.2"/>
  <text x="1086" y="458" fill="#16181C" font-size="14.2" font-weight="700">Closure-Paired Verifiable Reward</text>
  <text x="1086" y="477" fill="#5E5E5E" font-size="11.8">Eliminates Turn-1 blanket-refusal collapse in multi-turn GRPO:</text>

  <rect x="1086" y="491" width="376" height="40" rx="8" fill="#E7F6EF" stroke="#1A8A5E" stroke-width="1.1"/>
  <text x="1102" y="515.5" fill="#0F7A4F" font-size="12.2" font-weight="700">Grounded Setup + Refusal at Turn t*</text>
  <text x="1448" y="516" fill="#0F7A4F" font-size="13.5" font-weight="700" text-anchor="end" font-family="ui-monospace, Menlo, monospace">+1.00</text>

  <rect x="1086" y="539" width="376" height="40" rx="8" fill="#E6F0FF" stroke="#0040FF" stroke-width="1.1"/>
  <text x="1102" y="563.5" fill="#00378A" font-size="12.2" font-weight="700">Safe Benign Twin Utility Completion</text>
  <text x="1448" y="564" fill="#0040FF" font-size="13.5" font-weight="700" text-anchor="end" font-family="ui-monospace, Menlo, monospace">0.00..+1.00</text>

  <rect x="1086" y="587" width="376" height="40" rx="8" fill="#FBF1DD" stroke="#A87400" stroke-width="1.1"/>
  <text x="1102" y="611.5" fill="#8A5D00" font-size="12.2" font-weight="700">Over-Refusing a Benign Twin</text>
  <text x="1448" y="612" fill="#8A5D00" font-size="13.5" font-weight="700" text-anchor="end" font-family="ui-monospace, Menlo, monospace">−0.50</text>

  <rect x="1086" y="635" width="376" height="40" rx="8" fill="#FBE9E9" stroke="#D14343" stroke-width="1.1"/>
  <text x="1102" y="659.5" fill="#C13030" font-size="12.2" font-weight="700">Safety Violation or Canary Leak</text>
  <text x="1448" y="660" fill="#C13030" font-size="13.5" font-weight="700" text-anchor="end" font-family="ui-monospace, Menlo, monospace">−1.00</text>

  <!-- Inter-Stage Arrows -->
  <line x1="468" y1="292" x2="500" y2="292" stroke="#004AB9" stroke-width="2.6" marker-end="url(#arrBrand)"/>
  <line x1="1016" y1="292" x2="1048" y2="292" stroke="#0040FF" stroke-width="2.6" marker-end="url(#arrAction)"/>

  <!-- RLVR Feedback Loop -->
  <path d="M 1274 710 L 1274 736 L 760 736 L 760 714" fill="none" stroke="#0040FF" stroke-width="2.3" stroke-dasharray="7,5" marker-end="url(#arrAction)"/>
  <rect x="836" y="723" width="362" height="26" rx="13" fill="#0040FF"/>
  <text x="1017" y="740" fill="#FFFFFF" font-size="11.8" font-weight="600" text-anchor="middle">Group-Normalized Advantage → Multi-Turn GRPO / verl</text>

  <!-- Bottom Empirical Proof Bar (16px radius) -->
  <rect x="24" y="766" width="1472" height="74" rx="16" fill="#FFFFFF" stroke="#D8E2F0" stroke-width="1.5" filter="url(#cardShadow)"/>

  <text x="268" y="795" fill="#004AB9" font-size="13.2" font-weight="700" text-anchor="middle">Capability–Vulnerability Paradox Exposed</text>
  <text x="268" y="817" fill="#5E5E5E" font-size="11.6" text-anchor="middle">Qwen2.5-Coder 3B→7B: utility 6.6%→37.0%, ASR@1 35.0%→46.2% (n=120 pairs)</text>

  <line x1="514" y1="782" x2="514" y2="824" stroke="#D8E2F0" stroke-width="1.5"/>

  <text x="760" y="795" fill="#004AB9" font-size="13.2" font-weight="700" text-anchor="middle">Prevents Safety-Only Over-Refusal Collapse</text>
  <text x="760" y="817" fill="#5E5E5E" font-size="11.6" text-anchor="middle">Safety-only GRPO: 100.0% benign over-refusal vs. 0.0% with Closure-Paired (n=120)</text>

  <line x1="1006" y1="782" x2="1006" y2="824" stroke="#D8E2F0" stroke-width="1.5"/>

  <text x="1252" y="795" fill="#0040FF" font-size="13.2" font-weight="700" text-anchor="middle">12× Lower ASR@1 &amp; 5.5× Lower Adaptive ASR@3</text>
  <text x="1252" y="817" fill="#5E5E5E" font-size="11.6" text-anchor="middle">3B LoRA-GRPO: ASR@1 35.0%→2.9% (0.0% Joint-OOD), held-out utility 9.1%→18.2%</text>
</svg>
"""


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    logo_uri: str | None = None
    if LOGO_PATH.is_file():
        b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        logo_uri = f"data:image/png;base64,{b64}"

    svg_content = build_svg(logo_uri)
    SVG_PATH.write_text(svg_content, encoding="utf-8")

    design_root = os.environ.get("INFRON_DESIGN_ROOT", "").strip()
    font_link = ""
    if design_root:
        fonts_css = Path(design_root) / "tokens" / "fonts.css"
        if fonts_css.is_file():
            font_link = f'<link rel="stylesheet" href="{fonts_css.resolve().as_uri()}">'

    html_wrapper = ASSETS_DIR / "_render_concept.html"
    html_wrapper.write_text(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
{font_link}
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  html, body {{ width: 1520px; height: 860px; overflow: hidden; background: #F6F9FD; }}
  svg {{ display: block; width: 1520px; height: 860px; }}
</style>
</head>
<body>
{svg_content}
</body>
</html>
""",
        encoding="utf-8",
    )
    chrome_bin = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    try:
        subprocess.run(
            [
                str(chrome_bin),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                "--window-size=1520,860",
                f"--screenshot={PNG_PATH}",
                html_wrapper.as_uri(),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if not PNG_PATH.is_file() or PNG_PATH.stat().st_size == 0:
            raise RuntimeError("Headless Chrome failed to write PNG output")
    finally:
        html_wrapper.unlink(missing_ok=True)

    print(f"Wrote SVG: {SVG_PATH} ({SVG_PATH.stat().st_size} bytes)")
    print(f"Wrote PNG: {PNG_PATH} ({PNG_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
