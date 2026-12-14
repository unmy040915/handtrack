//
//  HandTracker.swift
//  handtrack
//
//  カメラ映像を取得し、Vision で手の関節を検出して合掌かどうかを判定する。
//

import AVFoundation
import CoreGraphics
import Observation
import Vision

/// 1フレーム分の検出結果（メインスレッドへ渡す値）
nonisolated struct HandFrame: Sendable {
    /// 各手の関節位置（画像左上原点・0〜1 正規化）。
    /// 並びは HandSkeleton.joints と同じで、信頼度が低い関節は nil
    var hands: [[CGPoint?]] = []
    /// カメラ画像サイズ（縦向き）
    var imageSize: CGSize = CGSize(width: 1080, height: 1920)
    /// このフレームで合掌と判定されたか
    var isGassho: Bool = false
    /// 判定の内訳（画面下に表示して調整に使う）
    var debugText: String = ""
}

/// UI が監視する状態
@Observable
final class HandTracker {
    var frame = HandFrame()
    /// 数フレーム続いたときだけ true にして、ちらつきを抑える
    var isGassho = false
    var cameraDenied = false

    private let camera = CameraPipeline()
    var cameraSession: AVCaptureSession { camera.session }
    private var hitStreak = 0
    private var missStreak = 0

    func start() {
        camera.onFrame = { [weak self] result in
            Task { @MainActor [weak self] in self?.apply(result) }
        }
        Task {
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            guard granted else { cameraDenied = true; return }
            camera.start()
        }
    }

    func stop() { camera.stop() }

    private func apply(_ result: HandFrame) {
        frame = result
        if result.isGassho {
            hitStreak += 1
            missStreak = 0
            if hitStreak >= 4 { isGassho = true }
        } else {
            missStreak += 1
            hitStreak = 0
            if missStreak >= 8 { isGassho = false }
        }
    }
}

/// カメラと Vision の処理（バックグラウンドキューで動く）
nonisolated final class CameraPipeline: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    var onFrame: (@Sendable (HandFrame) -> Void)?

    private let sessionQueue = DispatchQueue(label: "handtrack.session")
    private let videoQueue = DispatchQueue(label: "handtrack.video")
    private var configured = false

    private let detector = GasshoDetector()

    private let handRequest: VNDetectHumanHandPoseRequest = {
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 2
        return request
    }()

    func start() {
        sessionQueue.async {
            if !self.configured { self.configure() }
            if !self.session.isRunning { self.session.startRunning() }
        }
    }

    func stop() {
        sessionQueue.async {
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    private func configure() {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.sessionPreset = .high

        guard
            let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front),
            let input = try? AVCaptureDeviceInput(device: device),
            session.canAddInput(input)
        else { return }
        session.addInput(input)

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.setSampleBufferDelegate(self, queue: videoQueue)
        guard session.canAddOutput(output) else { return }
        session.addOutput(output)

        // バッファはセンサー本来の横向き・反転なしのまま受け取り、
        // 回転と左右反転は Vision の orientation で指定する
        if let connection = output.connection(with: .video), connection.isVideoMirroringSupported {
            connection.automaticallyAdjustsVideoMirroring = false
            connection.isVideoMirrored = false
        }
        configured = true
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let width = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let height = CGFloat(CVPixelBufferGetHeight(pixelBuffer))

        // 横長バッファなら、縦持ちのフロントカメラ（画面と同じ鏡像）として解釈させる
        let isLandscapeBuffer = width > height
        let orientation: CGImagePropertyOrientation = isLandscapeBuffer ? .leftMirrored : .upMirrored
        // Vision の結果は回転後の画像基準なので、サイズも縦向きにそろえる
        let size = isLandscapeBuffer ? CGSize(width: height, height: width) : CGSize(width: width, height: height)

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation)
        var result = HandFrame(imageSize: size)
        do {
            try handler.perform([handRequest])
            let observations = handRequest.results ?? []
            result.hands = observations.map(Self.drawablePoints)
            let judgement = detector.judge(observations)
            result.isGassho = judgement.isGassho
            result.debugText = "手: \(observations.count)  \(judgement.reason)"
        } catch {
            // 検出失敗時は空の結果を返す
        }
        onFrame?(result)
    }

    /// 描画用に HandSkeleton.joints の順で関節を取り出し、左上原点に変換
    private static func drawablePoints(_ observation: VNHumanHandPoseObservation) -> [CGPoint?] {
        HandSkeleton.joints.map { joint in
            guard let p = try? observation.recognizedPoint(joint), p.confidence > 0.1 else { return nil }
            return CGPoint(x: p.location.x, y: 1 - p.location.y)
        }
    }
}

/// 合掌判定
///
/// 手のひらを合わせるとカメラからは手が真横（エッジ）に見えるため、Vision は
/// 関節を少ししか拾えず、手首が取れないことも多い。また合掌の向き（指が上・横）も
/// カメラの置き方で変わる。そこで向きや特定の関節に頼らず、
/// 「見えている関節の集まり」の位置と形で判定する。
///  1. 2つの手がほぼ同じ場所に重なっている
///  2. 2つの手の対応する指先同士が近い
///  3. 直前に2つの手が近づいていて、今は細長い手（真横から見た手）が1つだけ見えている
/// （videoQueue 上からのみ呼ばれる）
nonisolated final class GasshoDetector {
    struct Judgement {
        var isGassho: Bool
        var reason: String
    }

    /// 1つの手の、見えている関節の形
    private struct Blob {
        var points: [CGPoint]
        var center: CGPoint
        /// 長い方向の長さと、それに直交する方向の厚み
        var length: CGFloat
        var thickness: CGFloat
        var observation: VNHumanHandPoseObservation
    }

    /// 判定に使う関節の信頼度の下限（横向きだと信頼度がかなり下がるので低め）
    private let minConfidence: Float = 0.05
    /// 両手が近くにあった時刻と位置（片手しか見えなくなったときの判定に使う）
    private var lastCloseTime: TimeInterval = -.infinity
    private var lastCloseCenter: CGPoint = .zero
    private var lastCloseLength: CGFloat = 0
    /// 最後に合掌と判定した時刻と位置
    private var lastGasshoTime: TimeInterval = -.infinity
    private var lastGasshoCenter: CGPoint = .zero

    private static let tips: [VNHumanHandPoseObservation.JointName] = [.thumbTip, .indexTip, .middleTip, .ringTip, .littleTip]

    func judge(_ observations: [VNHumanHandPoseObservation]) -> Judgement {
        let now = ProcessInfo.processInfo.systemUptime
        let blobs = observations.compactMap(makeBlob)

        var judgement: Judgement
        switch blobs.count {
        case 2...: judgement = judgeTwo(blobs[0], blobs[1], now: now)
        case 1: judgement = judgeOne(blobs[0], now: now)
        default: judgement = Judgement(isGassho: false, reason: "手が見つかりません")
        }
        if judgement.isGassho {
            lastGasshoTime = now
            lastGasshoCenter = blobs.count >= 2
                ? midpoint(blobs[0].center, blobs[1].center)
                : blobs.first?.center ?? lastGasshoCenter
        }
        return judgement
    }

    // MARK: - 2つの手が見えているとき

    private func judgeTwo(_ a: Blob, _ b: Blob, now: TimeInterval) -> Judgement {
        let length = max((a.length + b.length) / 2, 0.02)
        let gap = distance(a.center, b.center) / length

        // 近づいている → 片手しか見えなくなったときのために記録
        if gap < 2.0 {
            lastCloseTime = now
            lastCloseCenter = midpoint(a.center, b.center)
            lastCloseLength = length
        }

        // 1. ほぼ同じ場所に重なっている
        if gap < 0.5 {
            return Judgement(isGassho: true, reason: String(format: "2つ: 重なり %.2f", gap))
        }

        // 2. 対応する指先同士が近い（向きは問わない）
        var close = 0, checked = 0
        for tip in Self.tips {
            guard let ta = point(a.observation, tip), let tb = point(b.observation, tip) else { continue }
            checked += 1
            if distance(ta, tb) < length * 0.35 { close += 1 }
        }
        let tipsOK = checked >= 2 && close >= max(2, checked - 1)
        return Judgement(
            isGassho: tipsOK,
            reason: String(format: "2つ: 距離 %.2f 指先 %d/%d", gap, close, checked)
        )
    }

    // MARK: - 1つしか見えていないとき（真横から見た合掌）

    private func judgeOne(_ blob: Blob, now: TimeInterval) -> Judgement {
        let ratio = blob.thickness / max(blob.length, 0.0001)
        // 真横から見た平らな手は細長い
        let slim = ratio < 0.4

        let recentlyClose = now - lastCloseTime < 2.0
            && distance(blob.center, lastCloseCenter) < max(blob.length, lastCloseLength) * 1.5
        let continuing = now - lastGasshoTime < 0.7
            && distance(blob.center, lastGasshoCenter) < blob.length * 1.0

        let ok = slim && (recentlyClose || continuing)
        var reason = String(format: "1つ: 厚み/長さ %.2f 点%d", ratio, blob.points.count)
        if !slim { reason += " 太い" }
        if !(recentlyClose || continuing) { reason += " 両手の接近なし" }
        return Judgement(isGassho: ok, reason: reason)
    }

    // MARK: - ヘルパー

    /// 見えている関節から、中心・長さ・厚み（主成分方向の広がり）を求める
    private func makeBlob(_ o: VNHumanHandPoseObservation) -> Blob? {
        guard let all = try? o.recognizedPoints(.all) else { return nil }
        let pts = all.values.filter { $0.confidence > minConfidence }.map(\.location)
        guard pts.count >= 3 else { return nil }

        let n = CGFloat(pts.count)
        let cx = pts.map(\.x).reduce(0, +) / n
        let cy = pts.map(\.y).reduce(0, +) / n

        // 共分散行列から長い方向（主軸）を求める
        var sxx: CGFloat = 0, syy: CGFloat = 0, sxy: CGFloat = 0
        for p in pts {
            let dx = p.x - cx, dy = p.y - cy
            sxx += dx * dx; syy += dy * dy; sxy += dx * dy
        }
        let angle = 0.5 * atan2(2 * sxy, sxx - syy)
        let ux = cos(angle), uy = sin(angle)

        var minU = CGFloat.infinity, maxU = -CGFloat.infinity
        var minV = CGFloat.infinity, maxV = -CGFloat.infinity
        for p in pts {
            let dx = p.x - cx, dy = p.y - cy
            let u = dx * ux + dy * uy
            let v = -dx * uy + dy * ux
            minU = min(minU, u); maxU = max(maxU, u)
            minV = min(minV, v); maxV = max(maxV, v)
        }
        return Blob(points: pts, center: CGPoint(x: cx, y: cy),
                    length: maxU - minU, thickness: maxV - minV, observation: o)
    }

    private func point(_ o: VNHumanHandPoseObservation, _ joint: VNHumanHandPoseObservation.JointName) -> CGPoint? {
        guard let p = try? o.recognizedPoint(joint), p.confidence > minConfidence else { return nil }
        return p.location
    }

    private func midpoint(_ p: CGPoint, _ q: CGPoint) -> CGPoint {
        CGPoint(x: (p.x + q.x) / 2, y: (p.y + q.y) / 2)
    }

    private func distance(_ p: CGPoint, _ q: CGPoint) -> CGFloat {
        hypot(p.x - q.x, p.y - q.y)
    }
}

/// 手の骨格（関節の並びと、線で結ぶ関節の組）
nonisolated enum HandSkeleton {
    static let joints: [VNHumanHandPoseObservation.JointName] = [
        .wrist,
        .thumbCMC, .thumbMP, .thumbIP, .thumbTip,
        .indexMCP, .indexPIP, .indexDIP, .indexTip,
        .middleMCP, .middlePIP, .middleDIP, .middleTip,
        .ringMCP, .ringPIP, .ringDIP, .ringTip,
        .littleMCP, .littlePIP, .littleDIP, .littleTip,
    ]

    /// joints のインデックス同士の組。各指を手首から指先まで結び、指の付け根同士も結ぶ
    static let bones: [(Int, Int)] = {
        var bones: [(Int, Int)] = []
        for finger in 0..<5 {
            let base = 1 + finger * 4
            bones.append((0, base))
            for i in 0..<3 { bones.append((base + i, base + i + 1)) }
        }
        // 手のひら（人差し指〜小指の付け根）
        bones += [(5, 9), (9, 13), (13, 17)]
        return bones
    }()
}
