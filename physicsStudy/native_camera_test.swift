// Native macOS capture with explicit device format and frame duration.
// Usage: swift native_camera_test.swift OUTPUT_DIRECTORY [FORMAT_INDEX] [FPS] [SECONDS]
import AVFoundation
import CoreImage
import Foundation

let arguments = CommandLine.arguments
if arguments.count < 2 { fatalError("Usage: native_camera_test.swift OUTPUT_DIRECTORY [FORMAT_INDEX=7] [FPS=100] [SECONDS=10]") }
let folder = URL(fileURLWithPath: arguments[1], isDirectory: true)
let index = arguments.count > 2 ? Int(arguments[2])! : 7
let fps = arguments.count > 3 ? Double(arguments[3])! : 100
let seconds = arguments.count > 4 ? Double(arguments[4])! : 10
try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
let devices = AVCaptureDevice.devices(for: .video)
guard let device = devices.first(where: { $0.localizedName.contains("Arducam") }) else { fatalError("Arducam not found") }
guard device.formats.indices.contains(index), fps > 0, seconds > 0 else { fatalError("Invalid format or duration") }
let format = device.formats[index]
guard format.videoSupportedFrameRateRanges.contains(where: { fps >= $0.minFrameRate - 0.001 && fps <= $0.maxFrameRate + 0.001 }) else { fatalError("FPS not supported for format") }

class Receiver: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    var times: [Double] = []
    var arrivals: [Double] = []
    var lastImage: CVPixelBuffer?
    var dropped = 0
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        times.append(CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer)))
        arrivals.append(ProcessInfo.processInfo.systemUptime)
        lastImage = CMSampleBufferGetImageBuffer(sampleBuffer)
    }
    func captureOutput(_ output: AVCaptureOutput, didDrop sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) { dropped += 1 }
}
let session = AVCaptureSession()
let receiver = Receiver()
let queue = DispatchQueue(label: "physicsStudy.native.frames")
let output = AVCaptureVideoDataOutput()
output.alwaysDiscardsLateVideoFrames = true
let requestedDimensions = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange]
output.setSampleBufferDelegate(receiver, queue: queue)
session.beginConfiguration()
let input = try AVCaptureDeviceInput(device: device)
guard session.canAddInput(input) else { fatalError("Cannot add input") }
session.addInput(input)
guard session.canAddOutput(output) else { fatalError("Cannot add output") }
session.addOutput(output)
if requestedDimensions.width == 1280 && requestedDimensions.height == 720 {
    session.sessionPreset = .hd1280x720
} else if requestedDimensions.width == 1920 && requestedDimensions.height == 1080 {
    session.sessionPreset = .hd1920x1080
}
session.commitConfiguration()
session.startRunning()
try device.lockForConfiguration()
let currentDimensions = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
if currentDimensions.width != requestedDimensions.width || currentDimensions.height != requestedDimensions.height || CMFormatDescriptionGetMediaSubType(device.activeFormat.formatDescription) != CMFormatDescriptionGetMediaSubType(format.formatDescription) {
    device.activeFormat = format
}
let range = device.activeFormat.videoSupportedFrameRateRanges.min { abs($0.maxFrameRate - fps) < abs($1.maxFrameRate - fps) }!
let duration = range.minFrameDuration
device.activeVideoMinFrameDuration = duration
device.activeVideoMaxFrameDuration = duration
device.unlockForConfiguration()
RunLoop.current.run(until: Date().addingTimeInterval(2))
queue.sync { receiver.times.removeAll(); receiver.arrivals.removeAll(); receiver.lastImage = nil; receiver.dropped = 0 }
print("Native capture: \(device.localizedName), format \(index), \(format), requested \(fps) FPS", terminator: "\n")
print("Active after start: \(device.activeFormat), duration \(CMTimeGetSeconds(device.activeVideoMinFrameDuration))")
RunLoop.current.run(until: Date().addingTimeInterval(seconds))
session.stopRunning()
queue.sync {
    let times = receiver.times
    var report: [String: Any] = ["device": device.localizedName, "format_index": index,
        "format": String(describing: format), "active_format": String(describing: device.activeFormat), "requested_fps": fps, "status": times.count > 1 ? "completed" : "no_frames", "frames": times.count,
        "delegate_dropped_frames": receiver.dropped, "timestamp_basis": "CMSampleBuffer presentation timestamps"]
    if times.count > 1 {
        report["presentation_fps"] = Double(times.count - 1) / (times.last! - times.first!)
        report["arrival_fps"] = Double(times.count - 1) / (receiver.arrivals.last! - receiver.arrivals.first!)
    }
    do {
        let csv = "frame,presentation_time_s,host_arrival_s\n" + times.indices.map { "\($0),\(times[$0]),\(receiver.arrivals[$0])" }.joined(separator: "\n")
        try csv.write(to: folder.appendingPathComponent("frames.csv"), atomically: true, encoding: .utf8)
        if let pixels = receiver.lastImage {
            let image = CIImage(cvPixelBuffer: pixels)
            try CIContext().writePNGRepresentation(of: image, to: folder.appendingPathComponent("frame.png"), format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
            report["actual_image_size"] = [CVPixelBufferGetWidth(pixels), CVPixelBufferGetHeight(pixels)]
        }
        let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: folder.appendingPathComponent("report.json"))
        print(String(data: data, encoding: .utf8)!)
    } catch { print("Saving failed: \(error)") }
}
output.setSampleBufferDelegate(nil, queue: nil)
if receiver.times.count < 2 { exit(1) }
