# Guía de depuración por flujo

Puntos de interrupción para seguir cada flujo de punta a punta entre la API (.NET) y el servicio de IA (Python).
Las rutas **BE** son relativas a `CarlynCorpsa-be/src/`; las **IA**, a `CarlynCorpsa-ia/inference/carlyn_inference/`.

> Las líneas corresponden al código del 25/11/2026. Si editas un archivo, las líneas pueden moverse: busca el texto de la columna «Código».

## Preparación

**API en Visual Studio**
1. Abre `Carlyn.slnx`, perfil **http** (puerto 5000), y arranca con F5.
2. *Depurar → Ventanas → Puntos de interrupción* (Ctrl+Alt+B) → botón **Importar** → elige un archivo de
   `docs/depuracion/visual-studio/`: uno por flujo (`02-eventos.xml`, …) o `00-todos.xml`.
   Cada punto lleva la etiqueta de su flujo: en esa ventana puedes filtrar por etiqueta y desactivar los que no uses.
3. Si la importación falla, ponlos a mano: Ctrl+G (ir a línea) y F9.

**IA en VS Code**
1. Abre la carpeta `CarlynCorpsa-ia` (con la extensión *Python Debugger*). Ya tiene `.vscode/launch.json`.
2. Pon los puntos: Ctrl+P → escribe `worker.py:143` → Enter → F9.
3. Arranca con F5 → «IA: carlyn_inference». La API debe estar corriendo antes.

**Ten en cuenta al detenerte**
- Si pausas la **IA** más de 60 s, la API marca sus cámaras como *Offline* (falta de heartbeat). Es normal.
- Si pausas la **API**, la IA recibe *timeout* (10 s) y reintenta con espera creciente: no se pierden eventos.
- Los puntos marcados con ⟳ están en bucles que se ejecutan en cada cuadro o cada segundo. Clic derecho sobre el
  punto → **Condiciones** (VS) / **Edit Breakpoint** (VS Code) y pon un *hit count* o una condición, por ejemplo
  `events` (solo cuando hay eventos) o `self.camera.name == "CamaraMiguel"`.

---

## 1. Arranque de la IA y configuración (ETag)

**Cómo dispararlo:** arranca la IA con F5. Luego espera 30 s (segunda consulta → 304) o cambia algo en el front.

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 | IA | `__main__.py:14` | `settings = Settings.from_env()` | Variables de entorno leídas (claves, URL de la API, modelos) |
| 2 | IA | `__main__.py:23` | `service.start()` | Aquí nacen los hilos `outbox`, `config` y `heartbeat` |
| 3 | IA | `service.py:60` | `status, data, etag = self.api.get_config(self._etag)` | `self._etag`: `None` la primera vez, luego el último ETag |
| 4 | IA | `api_client.py:34` | `response = self.http.get("/api/ingest/config", ...)` | El header `If-None-Match` que se envía |
| 5 | BE | `Carlyn.Api/Security/ApiKeyAuthentication.cs:27` | `var provided = Encoding.UTF8.GetBytes(values[0]!);` | La `X-Api-Key` recibida y qué nodo coincide (`node`) |
| 6 | BE | `Carlyn.Api/Endpoints/IngestEndpoints.cs:27` | `var config = await service.GetConfigAsync(...)` | `http.User.NodeId()` = `gpu-01` |
| 7 | BE | `Carlyn.Application/Ingest/NodeConfigService.cs:18` | `var enabledCameras = await cameras.ListWithZonesAsync(...)` | Cámaras activas con sus zonas y reglas |
| 8 | BE | `Carlyn.Application/Ingest/NodeConfigService.cs:38` | `var hash = SHA256.HashData(...)` | El contenido que entra al hash (F10 y mira `hash`) |
| 9 | BE | `Carlyn.Api/Endpoints/IngestEndpoints.cs:30` | `return http.Request.Headers.IfNoneMatch == etag ? ...` | Compara `IfNoneMatch` con `etag`: igual → 304 |
| 10 | IA | `service.py:66` | `if status == 304:` | 304 → no hace nada |
| 11 | IA | `service.py:69` | `self.apply(config_module.parse(data))` | Configuración nueva → se aplica |
| 12 | IA | `service.py:91` | `worker = self.workers[camera.id] = self.worker_factory(...)` | **Aquí se crea cada worker** (uno por cámara) |
| 13 | IA | `service.py:94` | `worker.update_camera(camera, node)` | Solo cambiaron zonas o reglas: no se reinicia el video |

## 2. Un cuadro dentro del worker (detección y reglas)

**Cómo dispararlo:** ponte frente a la webcam (`CamaraMiguel`) sin mandil ni traje dentro de la zona «Peligro».
Para una caída: acuéstate en el piso frente a la cámara unos 3 s.

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 | IA | `worker.py:96` | `self.detector = create_detector(...)` | Carga de YOLO con las clases EPP y el bloque `inference` |
| 2 | IA | `worker.py:99` | `self.reader = open_source(self.source, ...)` | `self.source`: RTSP con credenciales, `webcam:0` o ventana |
| 3 ⟳ | IA | `worker.py:108` | `frame, ts = self.reader.read()` | Cada cuadro. `frame.shape` = resolución |
| 4 ⟳ | IA | `worker.py:114` | `self.no_signal = self.signal.reason(time.time())` | Detección de «sin señal» (canal negro del DVR) |
| 5 ⟳ | IA | `worker.py:143` | `detections = self.detector.detect(frame, detect_objects)` | `detections.persons`: caja, `track_id`, EPP detectado |
| 6 ⟳ | IA | `worker.py:144` | `events = engine.update(now, ...)` | Entra al motor de reglas |
| 7 ⟳ | IA | `rules/engine.py:59` | `for rule in self._person_zone_rules:` | `track.zones`: en qué zonas está cada persona |
| 8 | IA | `rules/epp.py:30` | `missing = Counter(...)` | Ventana de cuadros: qué EPP faltó en cada uno |
| 9 | IA | `rules/epp.py:33` | `return [person_event(...)]` | **Se genera el evento de EPP** (≥ 70 % de cuadros sin el EPP) |
| 10 | IA | `rules/fall.py:22` | `if duration >= max(rule.min_duration_sec, MIN_FALL_SEC) ...` | Persona caída: duración y confianza |
| 11 | IA | `rules/fall.py:24` | `return [person_event(...)]` | **Se genera el posible accidente** |
| 12 | IA | `worker.py:152` | `snapshot = evidence_image(...)` | Foto de evidencia con la caja dibujada y rostros pixelados |
| 13 | IA | `api_client.py:139` | `self._events.append(_PendingEvent(payload, snapshot))` | El evento queda en la cola del Outbox (`payload`) |

## 3. Envío del evento y alerta en el front

**Cómo dispararlo:** continúa desde el flujo 2 (o deja que ocurra un evento). Ten el front abierto en Monitoreo.

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 | IA | `api_client.py:190` | `result = self.api.post_events(...)` | El lote que se envía (máx. 100) |
| 2 | BE | `Carlyn.Api/Endpoints/IngestEndpoints.cs:37` | `TypedResults.Ok(await service.IngestEventsAsync(...))` | El `request` deserializado |
| 3 | BE | `Carlyn.Application/Ingest/EventIngestService.cs:27` | `var existing = await events.GetExistingClientIdsAsync(...)` | Ids que ya estaban en la base |
| 4 | BE | `Carlyn.Application/Ingest/EventIngestService.cs:38` | `duplicates.Add(dto.ClientEventId);` | Solo para en reintentos (idempotencia) |
| 5 | BE | `Carlyn.Application/Ingest/EventIngestService.cs:41` | `var error = TryCreate(...)` | F11 para entrar a las validaciones |
| 6 | BE | `Carlyn.Application/Ingest/EventIngestService.cs:108` | `created = DetectionEvent.Create(...)` | `rule?.Severity`, `rule?.RequiresValidation` |
| 7 | BE | `Carlyn.Domain/Entities/DetectionEvent.cs:47` | `if (clientEventId == Guid.Empty)` | Validaciones del dominio |
| 8 | BE | `Carlyn.Domain/Entities/DetectionEvent.cs:71` | `ValidationStatus = requiresValidation \|\| ...` | Accidente → siempre `PendingValidation` |
| 9 | BE | `Carlyn.Application/Ingest/EventIngestService.cs:45` | `rejected.Add(...)` | Solo para si un evento se rechaza: mira `error` |
| 10 | BE | `Carlyn.Application/Ingest/EventIngestService.cs:51` | `await unitOfWork.SaveChangesAsync(ct);` | INSERT en PostgreSQL |
| 11 | BE | `Carlyn.Application/Ingest/EventIngestService.cs:56` | `await notifier.AlertRaisedAsync(...)` | El mensaje que verá el front |
| 12 | BE | `Carlyn.Api/Realtime/AlertsHub.cs:28` | `hub.Clients.All.SendAsync("alertRaised", ...)` | **Sale por SignalR**: al continuar aparece la alerta |

## 4. Subida de la evidencia

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 | IA | `api_client.py:199` | `self.api.put_evidence(...)` | Solo para eventos no rechazados |
| 2 | BE | `Carlyn.Api/Endpoints/IngestEndpoints.cs:51` | `await service.SaveEvidenceAsync(...)` | `file.ContentType`, `file.Length` |
| 3 | BE | `Carlyn.Application/Ingest/EventIngestService.cs:65` | `var (allowed, maxBytes, extension) = ...` | Tipos y tamaños permitidos |
| 4 | BE | `Carlyn.Application/Ingest/EventIngestService.cs:75` | `await storage.SaveAsync(path, content, ct);` | `path` = `aaaa/mm/dd/<id>.jpg` en `data/evidence` |
| 5 | BE | `Carlyn.Domain/Entities/DetectionEvent.cs:79` | `if (_evidences.Any(e => e.Type == type))` | Registro de la evidencia en el evento |

## 5. Heartbeat y estado de las cámaras

**Cómo dispararlo:** ocurre solo cada ~15 s. Para ver *Offline*: detén la IA y espera 60 s.

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 ⟳ | IA | `service.py:101` | `self.api.heartbeat(...)` | Estado de todas las cámaras |
| 2 ⟳ | IA | `worker.py:196` | `"status": self.status,` | Cómo decide Online / Reconnecting / NoSignal |
| 3 ⟳ | BE | `Carlyn.Api/Endpoints/IngestEndpoints.cs:77` | `await service.HeartbeatAsync(...)` | |
| 4 ⟳ | BE | `Carlyn.Application/Ingest/HeartbeatService.cs:15` | `var now = time.GetUtcNow();` | Se usa la hora del servidor, no la del nodo |
| 5 | BE | `Carlyn.Application/Ingest/HeartbeatService.cs:30` | `await notifier.CameraStatusChangedAsync(...)` | Solo para si el estado cambió |
| 6 | BE | `Carlyn.Api/Realtime/AlertsHub.cs:34` | `hub.Clients.All.SendAsync("cameraStatusChanged", ...)` | |
| 7 ⟳ | BE | `Carlyn.Infrastructure/Events/CameraStatusMonitor.cs:57` | `var stale = (await cameras.ListAsync(...))...` | Cada 15 s: cámaras sin heartbeat → Offline |

## 6. Métricas (aforo, permanencia, inactividad)

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 ⟳ | IA | `worker.py:133` | `self.outbox.add_metrics(...)` | Métricas acumuladas por el motor |
| 2 ⟳ | IA | `api_client.py:210` | `result = self.api.post_metrics(kind, key, batch)` | `kind` = occupancy / dwell / inactivity |
| 3 ⟳ | BE | `Carlyn.Api/Endpoints/IngestEndpoints.cs:61` | `IngestOccupancyAsync` | |
| 4 ⟳ | BE | `Carlyn.Application/Ingest/MetricsIngestService.cs:27` | `await unitOfWork.SaveChangesAsync(ct);` | |
| 5 ⟳ | BE | `Carlyn.Api/Realtime/AlertsHub.cs:31` | `hub.Clients.All.SendAsync("occupancyUpdated", ...)` | Contador de personas en vivo del front |

## 7. Login, JWT y refresh token

**Cómo dispararlo:** inicia sesión en el front. Para el refresh: espera a que venza el access token o llama a `/api/auth/refresh` desde Scalar.

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 | BE | `Carlyn.Api/Endpoints/AuthEndpoints.cs:16` | `TypedResults.Ok(await auth.LoginAsync(...))` | |
| 2 | BE | `Carlyn.Infrastructure/Identity/AuthService.cs:23` | `var user = await users.FindByEmailAsync(...)` | Usuario encontrado o `null` |
| 3 | BE | `Carlyn.Infrastructure/Identity/AuthService.cs:33` | `if (!await users.CheckPasswordAsync(...))` | Contraseña; prueba también una incorrecta |
| 4 | BE | `Carlyn.Infrastructure/Identity/AuthService.cs:43` | `return await IssueTokensAsync(user, ct);` | |
| 5 | BE | `Carlyn.Infrastructure/Identity/AuthService.cs:100` | `var (accessToken, accessExpires) = ...` | |
| 6 | BE | `Carlyn.Infrastructure/Identity/JwtTokenService.cs:46` | `var claims = new List<Claim>` | Los claims del JWT (sub, email, role…) |
| 7 | BE | `Carlyn.Api/Endpoints/AuthEndpoints.cs:25` | `TypedResults.Ok(await auth.RefreshAsync(...))` | |
| 8 | BE | `Carlyn.Infrastructure/Identity/AuthService.cs:49` | `var stored = await db.Set<RefreshToken>()...` | Búsqueda por hash del refresh token |
| 9 | BE | `Carlyn.Infrastructure/Identity/AuthService.cs:55` | `await RevokeAllAsync(stored.UserId, now, ct);` | Solo si reutilizas un refresh token ya usado |
| 10 ⟳ | BE | `Carlyn.Api/Extensions/ApiServiceExtensions.cs:54` | `var token = context.Request.Query["access_token"];` | JWT de SignalR por la URL (para en cada petición) |

## 8. Validación de un evento por el supervisor

**Cómo dispararlo:** en el front, abre un evento pendiente y márcalo como confirmado o falso positivo.

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 | BE | `Carlyn.Api/Endpoints/EventEndpoints.cs:34` | `TypedResults.Ok(await service.ValidateAsync(...))` | |
| 2 | BE | `Carlyn.Application/Events/EventService.cs:28` | `var validation = ev.Validate(...)` | F11 para entrar al dominio |
| 3 | BE | `Carlyn.Domain/Entities/DetectionEvent.cs:92` | `if (Validation is not null)` | No se puede validar dos veces |
| 4 | BE | `Carlyn.Application/Events/EventService.cs:33` | `await notifier.EventValidatedAsync(...)` | |
| 5 | BE | `Carlyn.Api/Realtime/AlertsHub.cs:37` | `hub.Clients.All.SendAsync("eventValidated", ...)` | |

## 9. Cambio de configuración → recarga en la IA

**Cómo dispararlo:** en el front, edita una cámara (por ejemplo el FPS objetivo) o una zona y guarda.

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 | BE | `Carlyn.Api/Endpoints/ParametersEndpoints.cs:106` | `TypedResults.Ok(await service.UpdateAsync(...))` | |
| 2 | BE | `Carlyn.Application/Parameters/CameraService.cs:45` | `camera.Update(...)` | Cambio en la entidad (validado en el dominio) |
| 3 | BE | `Carlyn.Application/Parameters/CameraService.cs:129` | `await unitOfWork.SaveChangesAsync(ct);` | Aquí actúa el interceptor de auditoría |
| 4 | BE | `Carlyn.Application/Parameters/CameraService.cs:130` | `await inference.NotifyConfigurationChangedAsync(ct);` | |
| 5 | BE | `Carlyn.Application/Parameters/ZoneService.cs:149` | `await inference.NotifyConfigurationChangedAsync(ct);` | Lo mismo al editar zonas o reglas |
| 6 | BE | `Carlyn.Infrastructure/Inference/InferenceClient.cs:85` | `... "config/reload" ...` | Llamada a la IA con `X-Internal-Key` |
| 7 | IA | `server.py:82` | `service.request_reload()` | Despierta el hilo `config` → vuelve al flujo 1, paso 3 |
| 8 | IA | `service.py:87` | `worker.stop()` | Cambió fuente, FPS o `inference` → se reinicia el worker |

## 10. Video en vivo

**Cómo dispararlo:** abre `/monitoreo/en-vivo` en el front.

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 | BE | `Carlyn.Api/Endpoints/ParametersEndpoints.cs:51` | `var (token, expires) = tokens.Create(...)` | URL firmada temporal |
| 2 | BE | `Carlyn.Api/Security/StreamTokens.cs:22` | `var expires = time.GetUtcNow().Add(Lifetime);` | Contenido y firma del token |
| 3 | BE | `Carlyn.Api/Endpoints/ParametersEndpoints.cs:61` | `if (!tokens.Validate(token, id))` | |
| 4 | BE | `Carlyn.Infrastructure/Inference/InferenceClient.cs:61` | `response = await client.SendAsync(...)` | Proxy hacia la IA |
| 5 | IA | `server.py:49` | `worker = worker_or_404(camera_id)` | El worker de la cámara pedida |
| 6 | IA | `server.py:52` | `last = None` | Empieza a enviar cuadros MJPEG |

## 11. Errores (cualquier flujo)

| # | Proyecto | Archivo:línea | Código | Qué mirar |
|---|---|---|---|---|
| 1 | BE | `Carlyn.Api/Common/ExpectedExceptionMiddleware.cs:31` | `if (await handler.TryHandleAsync(...))` | Excepción esperada (validación, no encontrado…) |
| 2 | BE | `Carlyn.Api/Common/ApiExceptionHandler.cs:14` | `ProblemDetails problem = exception switch` | Cómo se convierte en 400 / 401 / 404 |
| 3 | IA | `api_client.py:171` | `self._backoff = min(60.0, ...)` | La API no respondió: reintento con espera creciente |
