# Voice MedicalCity — Serveur Self-Hosted pour OpenWhispr

Service de transcription vocale 100 % local (CPU, faster-whisper int8) destiné à `voice.medicalcity.ai`.

## Pourquoi ce service ?

Le dépôt officiel [OpenWhispr/openwhispr](https://github.com/OpenWhispr/openwhispr) est une application **desktop Electron** (sans serveur web auto-hébergeable ; le backend cloud `api.openwhispr.com` est propriétaire).
OpenWhispr propose nativement un mode **Self-Hosted** qui envoie les dictées à un serveur parlant le protocole OpenAI :
- `POST {Server URL}/audio/transcriptions` (multipart `file`, `language`, `prompt`, `model` optionnels)
- sans en-tête `Authorization`
- réponse JSON `{"text": "..."}`.

Ce service implémente exactement ce contrat (sur `/audio/transcriptions` **et** `/v1/audio/transcriptions`), accompagné d'une page web de dictée aux couleurs MedicalCity.

## Caractéristiques
- Modèle : `large-v3-turbo` (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`, intégré à l'image au build, multilingue dont le français).
- Inférence : `faster-whisper` CTranslate2 `int8` CPU, VAD Silero activé, `condition_on_previous_text=False` (limite les répétitions sur dictées courtes), `initial_prompt` supporté pour le vocabulaire médical.
- Conversion audio systématique en WAV 16 kHz mono via `ffmpeg` (compatible WebM/Opus d'Electron et du navigateur).
- Confidentialité : aucun appel sortant, fichiers temporaires supprimés après chaque requête, pas de stockage des transcriptions.
- Protection : limite de taille d'upload (25 Mo par défaut) + rate-limit par IP (60 requêtes / 5 min par défaut, compatible avec l'absence d'en-tête `Authorization` d'OpenWhispr).

## Configuration (variables d'environnement Coolify)
- `DEFAULT_LANGUAGE` : `fr` par défaut (`auto` pour détection automatique quand le client n'impose pas de langue).
- `CPU_THREADS` : 16 (défaut) · `NUM_WORKERS` : 2 · `MAX_CONCURRENT` : 4.

## Configuration du client OpenWhispr
1. Installer OpenWhispr depuis les Releases GitHub officielles.
2. `Settings` → `Transcription` → mode `Self-Hosted`.
3. `Server URL` : `https://voice.medicalcity.ai` (ou `https://voice.medicalcity.ai/v1`). `Model` : vide ou `large-v3-turbo`.

- `FR_INITIAL_PROMPT` : prompt contextuel français appliqué par défaut pour la terminologie médicale (inchangé si le client envoie son propre champ `prompt` ; mettre une valeur vide pour désactiver).
