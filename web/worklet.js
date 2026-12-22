// Mic samples -> 16 kHz mono 16-bit samples, posted in 100 ms chunks (the server's binary message).
// If the browser runs the audio at another rate, this resamples by straight-line steps.
// shortcut: no low-pass filter before resampling; fine for a test page, but the browser's own
// 16 kHz path (AudioContext({sampleRate: 16000}), tried first in index.html) is better.
class To16k extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000; // input samples per output sample
    this.pos = 0;                   // where the next output sample falls, in input samples
    this.last = 0;                  // last input sample of the previous block
    this.out = new Int16Array(1600);
    this.n = 0;
  }

  process(inputs) {
    const x = inputs[0][0];
    if (!x) return true;
    // Sample i of this block is x[i]; sample -1 is this.last.
    while (this.pos < x.length - 1) {
      const i = Math.floor(this.pos), f = this.pos - i;
      const a = i < 0 ? this.last : x[i];
      const v = a + (x[i + 1] - a) * f;
      this.out[this.n++] = Math.max(-32768, Math.min(32767, Math.round(v * 32768)));
      if (this.n === this.out.length) {
        this.port.postMessage(this.out.buffer.slice(0));
        this.n = 0;
      }
      this.pos += this.step;
    }
    this.pos -= x.length;
    this.last = x[x.length - 1];
    return true;
  }
}
registerProcessor("to-16k", To16k);
