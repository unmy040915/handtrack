//
//  ContentView.swift
//  handtrack
//
//  Created by 牟禮優汰 on 2026/12/14.
//

import SwiftUI

struct ContentView: View {
    @State private var tracker = HandTracker()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            CameraPreview(session: tracker.cameraSession)
                .ignoresSafeArea()

            // 検出した関節の点を重ねて表示
            HandOverlay(frame: tracker.frame)
                .ignoresSafeArea()

            if tracker.cameraDenied {
                Text("設定アプリでカメラへのアクセスを許可してください")
                    .padding()
                    .background(.regularMaterial, in: .rect(cornerRadius: 12))
            }
        }
        .overlay(alignment: .topTrailing) {
            if tracker.isGassho {
                Text("OK")
                    .font(.system(size: 44, weight: .heavy, design: .rounded))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 20)
                    .padding(.vertical, 8)
                    .background(.green, in: .capsule)
                    .padding()
                    .transition(.scale.combined(with: .opacity))
            }
        }
        .overlay(alignment: .bottom) {
            // 判定の内訳（うまく検知しないときの調整用）
            if !tracker.frame.debugText.isEmpty {
                Text(tracker.frame.debugText)
                    .font(.footnote.monospaced())
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(.ultraThinMaterial, in: .capsule)
                    .padding(.bottom, 8)
            }
        }
        .animation(.spring(duration: 0.25), value: tracker.isGassho)
        .onAppear { tracker.start() }
        .onDisappear { tracker.stop() }
    }
}

/// 関節の点を描画（プレビューと同じ aspect fill で座標を合わせる）
struct HandOverlay: View {
    let frame: HandFrame

    var body: some View {
        Canvas { context, size in
            let image = frame.imageSize
            let scale = max(size.width / image.width, size.height / image.height)
            let drawn = CGSize(width: image.width * scale, height: image.height * scale)
            let offset = CGPoint(x: (size.width - drawn.width) / 2, y: (size.height - drawn.height) / 2)
            let color: Color = frame.isGassho ? .green : .yellow

            for hand in frame.hands {
                let points = hand.map { p in
                    p.map { CGPoint(x: offset.x + $0.x * drawn.width, y: offset.y + $0.y * drawn.height) }
                }

                // 骨格の線（両端の関節が見えているものだけ）
                var lines = Path()
                for (a, b) in HandSkeleton.bones {
                    guard let pa = points[a], let pb = points[b] else { continue }
                    lines.move(to: pa)
                    lines.addLine(to: pb)
                }
                context.stroke(lines, with: .color(color.opacity(0.8)),
                               style: StrokeStyle(lineWidth: 3, lineCap: .round))

                // 関節の点
                for case let center? in points {
                    let rect = CGRect(x: center.x - 5, y: center.y - 5, width: 10, height: 10)
                    context.fill(Path(ellipseIn: rect), with: .color(color))
                }
            }
        }
        .allowsHitTesting(false)
    }
}

#Preview {
    ContentView()
}
