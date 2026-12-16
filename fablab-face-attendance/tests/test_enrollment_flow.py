"""End-to-end API enrollment with the CV inference boundary stubbed."""

import numpy as np
from fastapi.testclient import TestClient

from app.main import app


def test_photo_enrollment_persists_member_and_is_idempotent(tmp_path, monkeypatch):
    import app.database as dbmod
    import app.utils as utils
    import app.vision as vision

    monkeypatch.setattr(dbmod, 'DATABASE_PATH', str(tmp_path / 'enrollment.db'))
    dbmod.init_db()

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    embedding = np.linspace(-1.0, 1.0, 512, dtype=np.float64)
    embedding /= np.linalg.norm(embedding)

    monkeypatch.setattr(vision, 'decode_image', lambda _payload: frame.copy())
    monkeypatch.setattr(vision, 'analyze_frame', lambda _frame: {
        'face_count': 1,
        'quality_passed': True,
        'quality_reasons': [],
        'embedding': embedding.copy(),
    })
    monkeypatch.setattr(
        utils, 'save_frame',
        lambda *_args, **_kwargs: 'images/enrolled/TEST-001.jpg')

    payload = {
        'user_id': 'TEST-001',
        'name': 'Test Member',
        'email': 'test.member@srmist.edu.in',
        'password': 'secret1',
        'payment_status': 'active',
        'consent_given': True,
        'images': ['photo-one', 'photo-two'],
    }

    with TestClient(app, raise_server_exceptions=False) as client:
        first = client.post('/api/users/enroll', json=payload)
        assert first.status_code == 200, first.text
        assert first.json()['embeddings_stored'] == 2

        payload['name'] = 'Updated Member'
        second = client.post('/api/users/enroll', json=payload)
        assert second.status_code == 200, second.text

    conn = dbmod.get_connection()
    user = conn.execute(
        'SELECT name, face_embedding, consent_given FROM users WHERE user_id=?',
        ('TEST-001',),
    ).fetchone()
    token_count = conn.execute(
        'SELECT COUNT(*) FROM tokens WHERE user_id=? AND active=1',
        ('TEST-001',),
    ).fetchone()[0]
    conn.close()

    assert user['name'] == 'Updated Member'
    assert user['face_embedding'] is not None
    assert user['consent_given'] == 1
    assert token_count == 1


def test_enrollment_explains_photo_rejection(tmp_path, monkeypatch):
    import app.database as dbmod
    import app.vision as vision

    monkeypatch.setattr(dbmod, 'DATABASE_PATH', str(tmp_path / 'rejected.db'))
    dbmod.init_db()
    monkeypatch.setattr(
        vision, 'decode_image',
        lambda _payload: np.zeros((240, 240, 3), dtype=np.uint8))
    monkeypatch.setattr(vision, 'analyze_frame', lambda _frame: {
        'face_count': 1,
        'quality_passed': False,
        'quality_reasons': ['Face too blurry: variance 42.0 < 100'],
        'embedding': None,
    })

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post('/api/users/enroll', json={
            'user_id': 'TEST-REJECT',
            'name': 'Rejected Member',
            'email': 'reject@srmist.edu.in',
            'password': 'secret1',
            'consent_given': True,
            'images': ['blurry-photo'],
        })

    assert response.status_code == 422
    assert 'photo 1' in response.json()['detail']
    assert 'too blurry' in response.json()['detail'].lower()


def test_selective_model_execution_for_enrollment_and_liveness(monkeypatch):
    from types import SimpleNamespace
    from app.face_engine import FaceEngine
    from app.liveness import LivenessChecker
    import app.vision as vision

    ran = []

    class FakeModel:
        def __init__(self, name):
            self.name = name

        def get(self, _frame, face):
            ran.append((self.name, tuple(int(v) for v in face.bbox)))
            if self.name == 'recognition':
                face.embedding = np.ones(512, dtype=np.float32)
            elif self.name == 'landmark_2d_106':
                pts = np.zeros((106, 2), dtype=np.float32)
                pts[33:42, 0] = np.linspace(0, 10, 9)
                pts[33:42, 1] = 3.0
                pts[87:96, 0] = np.linspace(20, 30, 9)
                pts[87:96, 1] = 3.0
                face.landmark_2d_106 = pts

    def make_engine(bboxes):
        engine = object.__new__(FaceEngine)
        engine.min_face_size = 120
        engine.blur_threshold = 0
        engine.brightness_min = 0
        engine.brightness_max = 255
        engine.max_yaw = 25
        engine.max_pitch = 20
        engine.max_roll = 20
        engine.app = SimpleNamespace(
            det_model=SimpleNamespace(detect=lambda *_a, **_kw: (np.asarray(bboxes, dtype=np.float32), None)),
            models={
                'recognition': FakeModel('recognition'),
                'landmark_3d_68': FakeModel('landmark_3d_68'),
                'landmark_2d_106': FakeModel('landmark_2d_106'),
                'genderage': FakeModel('genderage'),
            },
        )
        return engine

    frame = np.full((300, 300, 3), 128, dtype=np.uint8)

    # Single-face enrollment skips landmark_2d_106 and genderage
    engine_one = make_engine([[20, 20, 180, 180, 0.99]])
    monkeypatch.setattr(vision, 'get_engine', lambda: engine_one)
    ran.clear()
    res = vision.analyze_frame(frame, single_face_only=True, include_blink_landmarks=False)
    assert res['face_count'] == 1
    assert {name for name, _ in ran} == {'recognition', 'landmark_3d_68'}

    # Multi-face enrollment aborts before running any downstream model
    engine_two = make_engine([[10, 10, 80, 80, 0.95], [100, 100, 260, 260, 0.99]])
    monkeypatch.setattr(vision, 'get_engine', lambda: engine_two)
    ran.clear()
    res_multi = vision.analyze_frame(frame, single_face_only=True, include_blink_landmarks=False)
    assert res_multi['face_count'] == 2
    assert ran == []

    # Standard burst analysis with 2 faces runs downstream models only on the largest face
    ran.clear()
    res_entry = vision.analyze_frame(frame)
    assert res_entry['face_count'] == 2
    assert ran == [
        ('recognition', (100, 100, 260, 260)),
        ('landmark_3d_68', (100, 100, 260, 260)),
        ('landmark_2d_106', (100, 100, 260, 260)),
    ]

    # Liveness burst skips 3D pose and genderage (and recognition when no ref embedding)
    ran.clear()
    LivenessChecker().check_liveness(frames_sequence=[frame], face_engine=engine_one)
    assert {name for name, _ in ran} == {'landmark_2d_106'}


def test_enrollment_does_not_block_on_slow_telegram(tmp_path, monkeypatch):
    import asyncio
    import time
    import app.database as dbmod
    import app.utils as utils
    import app.vision as vision
    from app.alerts import AlertService
    import app.notification_settings as settings

    monkeypatch.setattr(dbmod, 'DATABASE_PATH', str(tmp_path / 'fast-notify.db'))
    dbmod.init_db()
    settings.save_settings({'enabled': True, 'notify_on_enrollment': True})

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    embedding = np.linspace(-1.0, 1.0, 512, dtype=np.float64)
    embedding /= np.linalg.norm(embedding)

    monkeypatch.setattr(vision, 'decode_image', lambda _payload: frame.copy())
    monkeypatch.setattr(vision, 'analyze_frame', lambda _frame: {
        'face_count': 1,
        'quality_passed': True,
        'quality_reasons': [],
        'embedding': embedding.copy(),
    })
    monkeypatch.setattr(utils, 'save_frame', lambda *_a, **_kw: 'images/enrolled/FAST-001.jpg')

    def init_bot(self):
        self.enabled = True
        self.bot = object()

    async def slow_deliver(self, _alert_id):
        await asyncio.sleep(5)
        return True, 'Delivered'

    monkeypatch.setattr(AlertService, '__init__', init_bot)
    monkeypatch.setattr(AlertService, 'deliver', slow_deliver)

    with TestClient(app, raise_server_exceptions=False) as client:
        t0 = time.perf_counter()
        response = client.post('/api/users/enroll', json={
            'user_id': 'FAST-001',
            'name': 'Fast Member',
            'email': 'fast.member@srmist.edu.in',
            'password': 'secret1',
            'payment_status': 'active',
            'consent_given': True,
            'images': ['photo-one'],
        })
        elapsed = time.perf_counter() - t0

    assert response.status_code == 200, response.text
    assert elapsed < 2.0, f'Enrollment blocked on Telegram delivery ({elapsed:.2f}s)'
    conn = dbmod.get_connection()
    count = conn.execute("SELECT COUNT(*) FROM alerts WHERE alert_type='ENROLLMENT'").fetchone()[0]
    conn.close()
    assert count == 1
