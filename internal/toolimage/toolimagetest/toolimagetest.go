// Copyright 2026 Redpanda Data, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package toolimagetest builds real image bytes for tests, which pass the
// type sniffing that placeholder bytes fail.
package toolimagetest

import (
	"bytes"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
)

// PNG returns a blank PNG of the given size.
func PNG(width, height int) []byte {
	var buf bytes.Buffer

	_ = png.Encode(&buf, image.NewGray(image.Rect(0, 0, width, height)))

	return buf.Bytes()
}

// JPEG returns a blank JPEG of the given size.
func JPEG(width, height int) []byte {
	var buf bytes.Buffer

	_ = jpeg.Encode(&buf, image.NewGray(image.Rect(0, 0, width, height)), nil)

	return buf.Bytes()
}

// GIF returns a blank GIF of the given size.
func GIF(width, height int) []byte {
	var buf bytes.Buffer

	_ = gif.Encode(&buf, image.NewPaletted(image.Rect(0, 0, width, height), []color.Color{color.White}), nil)

	return buf.Bytes()
}

// WebP returns a 1x1 lossless WebP.
func WebP() []byte {
	return []byte("RIFF\x1a\x00\x00\x00WEBPVP8L\x0d\x00\x00\x00\x2f\x00\x00\x00\x10\x07\x10\x11\x11\x88\x88\xfe\x07\x00")
}
