# Security policy

## Supported versions

NeuralMap is pre-1.0. Security fixes are applied to the latest commit on the default branch.

## Reporting a vulnerability

Please do not disclose vulnerabilities in a public issue.

Use GitHub's private vulnerability-reporting flow from the repository **Security** tab. If private reporting is unavailable, contact [@yukteswar23](https://github.com/yukteswar23) through GitHub and request a private channel.

Include:

- the affected version or commit;
- reproduction steps or a minimal proof of concept;
- expected impact;
- any suggested mitigation.

Reports will be acknowledged as soon as practical. Please allow time to investigate and prepare a coordinated fix before public disclosure.

## Deployment note

NeuralMap serves local training evidence over HTTP. Keep the default loopback binding for local or SSH-tunnel use. When binding to a public interface, retain the generated access token and place the service behind an appropriate trusted network boundary.
