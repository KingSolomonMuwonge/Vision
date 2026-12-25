# Vision roadmap

This roadmap is provisional and will be refined as camera compatibility, hardware, and operator workflows are validated.

## Milestone 1 — Foundation
- [x] Create private GitHub repository
- [x] Add project overview and development principles
- [x] Add minimal FastAPI service and health endpoint
- [ ] Run the API locally
- [ ] Add automated tests and continuous integration

## Milestone 2 — Video input
- [ ] Define supported camera and file input formats
- [ ] Build a reconnecting RTSP ingestion component
- [ ] Handle credentials and stream failures safely
- [ ] Add an authorized recorded-video test fixture

## Milestone 3 — Detection and tracking
- [ ] Select and document a baseline detection model
- [ ] Add configurable frame sampling
- [ ] Add multi-object tracking
- [ ] Evaluate precision, recall, false alarms, latency, and hardware utilization

## Milestone 4 — Events and review
- [ ] Define event schema and severity policy
- [ ] Persist events with camera and timestamp context
- [ ] Add human review and acknowledgement workflow
- [ ] Add audit trail and configurable retention

## Milestone 5 — Operator dashboard
- [ ] Camera and stream status
- [ ] Live or recent video view
- [ ] Event timeline and filters
- [ ] Role-based access and secure authentication

## Milestone 6 — Deployment readiness
- [ ] Containerized local deployment
- [ ] On-premises / edge deployment guide
- [ ] Monitoring, backups, and upgrade strategy
- [ ] Security and privacy review

## Not in the first milestone
- Automated identity recognition
- Automated enforcement or consequential decisions without human review
- Claims of weapon or threat detection accuracy without dedicated validation
