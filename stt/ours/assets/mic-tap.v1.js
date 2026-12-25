/* The microphone tap for live words (mrLive in src/parts/modelrun.js). It runs on the browser's audio thread, so a busy page
   only makes sound arrive a little later, never go missing. It hands over 1024 samples at a time; on 'flush' it sends what is
   left and then 'done'; on 'stop' it ends. The version is in the file name: change the messages and the name together. */
registerProcessor('mic-tap', class extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(1024); this.n = 0; this.on = true;
    this.port.onmessage = (e) => {
      if (e.data === 'flush') { if (this.n) this.port.postMessage(this.buf.slice(0, this.n)); this.n = 0; this.port.postMessage('done'); }
      else if (e.data === 'stop') this.on = false;
    };
  }
  process(inputs) {
    const d = inputs[0] && inputs[0][0];
    if (d) for (let i = 0; i < d.length; i++) {
      this.buf[this.n++] = d[i];
      if (this.n === this.buf.length) { this.port.postMessage(this.buf, [this.buf.buffer]); this.buf = new Float32Array(1024); this.n = 0; }
    }
    return this.on;
  }
});
