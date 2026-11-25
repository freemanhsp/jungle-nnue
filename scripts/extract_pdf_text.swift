import Foundation
import PDFKit

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

guard CommandLine.arguments.count == 3 else {
    fail("Usage: swift scripts/extract_pdf_text.swift INPUT.pdf OUTPUT.txt")
}

let sourceURL = URL(fileURLWithPath: CommandLine.arguments[1]).standardizedFileURL
let outputURL = URL(fileURLWithPath: CommandLine.arguments[2]).standardizedFileURL
guard sourceURL != outputURL else {
    fail("Input and output must be different files.")
}
guard outputURL.pathExtension.lowercased() == "txt" else {
    fail("Output must use the .txt extension.")
}
guard let document = PDFDocument(url: sourceURL) else {
    fail("Cannot read PDF: \(sourceURL.path)")
}
guard document.pageCount > 0 else {
    fail("PDF has no pages: \(sourceURL.path)")
}

let output = (0..<document.pageCount).map { page in
    "\n--- Page \(page + 1) ---\n"
        + (document.page(at: page)?.string ?? "[No extractable text]")
}.joined(separator: "\n")

do {
    try FileManager.default.createDirectory(
        at: outputURL.deletingLastPathComponent(),
        withIntermediateDirectories: true
    )
    try output.write(to: outputURL, atomically: true, encoding: .utf8)
    print("Extracted \(document.pageCount) pages to \(outputURL.path)")
} catch {
    fail("Cannot write text: \(error.localizedDescription)")
}
