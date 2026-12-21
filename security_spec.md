# NeuSolver Studio — Firestore Security Specification

## 1. Data Invariants
1. Default-deny catch-all closes every unspecified path (`allow read, write: if false`).
2. `UserProfile` (`/users/{userId}`) stores PII (`email`) and may only be read, created, updated, or deleted by its verified owner (`request.auth.uid == userId && request.auth.token.email_verified == true`).
3. `SavedRun` (`/users/{userId}/runs/{runId}`) cannot exist without an existing parent `UserProfile` document at `/users/{userId}`.
4. `ownerId`, `uid`, and `createdAt` are immutable after creation; `createdAt` and `updatedAt` must equal `request.time`.
5. No blanket `list` access: `allow list` on `/users/{userId}/runs` explicitly checks `resource.data.ownerId == request.auth.uid` and `isOwner(userId)`.
6. All strings, IDs, enums, and numbers are strictly type- and range-checked; shadow fields are rejected via `hasAll` + `hasOnly` on `create` and `affectedKeys().hasOnly(...)` on `update`.

## 2. Adversarial Payloads ("Dirty Dozen")
1. **Unauthenticated read** of `/users/alice` → `PERMISSION_DENIED`.
2. **Cross-tenant profile read** (Bob reading `/users/alice`) → `PERMISSION_DENIED`.
3. **Unverified email write** (`email_verified: false`) creating `/users/alice` → `PERMISSION_DENIED`.
4. **UID spoofing** (Bob creating `/users/alice` with `uid: "bob"` or `/users/bob` with `uid: "alice"`) → `PERMISSION_DENIED`.
5. **Shadow field injection** (`isAdmin: true` added to `UserProfile` create) → `PERMISSION_DENIED`.
6. **Shadow field update** (`role: "admin"` patched into `UserProfile` update) → `PERMISSION_DENIED`.
7. **Orphaned run create** (`/users/alice/runs/r1` created when `/users/alice` does not exist) → `PERMISSION_DENIED`.
8. **Invalid ID poisoning** (1,500-char or symbol-containing `runId`) → `PERMISSION_DENIED`.
9. **Client timestamp forgery** (`createdAt` set to past date instead of `request.time`) → `PERMISSION_DENIED`.
10. **Immutable field tampering** (updating `ownerId` or `createdAt` on existing `SavedRun`) → `PERMISSION_DENIED`.
11. **Value poisoning** (`objectiveKmEq: "NaN"` or `title` exceeding 120 chars or invalid `routingProvider: "ftp"`) → `PERMISSION_DENIED`.
12. **Unfiltered cross-tenant list** (Bob listing `/users/alice/runs`) → `PERMISSION_DENIED`.
