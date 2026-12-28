# Security policy

Spectre-Sense is a hobbyist/local network tool. It listens on the LAN
(UDP 41235 for telemetry, HTTP 8090 for the viewer, HTTP 8080 on nodes for OTA
and provisioning) and nodes do not use authentication on those ports — run it
on a trusted network only and do not expose the ports to the internet.

If you find a vulnerability (for example in the OTA/provisioning endpoints, the
viewer's HTTP handlers, or the parser), please report it privately through
GitHub's "Report a vulnerability" / Security Advisories on this repository
rather than opening a public issue. We will respond as soon as we can.
