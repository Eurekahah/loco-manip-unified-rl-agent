class H264Receiver {
  constructor(url, canvas, onFrame, onClose, layout) {
    this.canvas = canvas;
    this.socket = new WebSocket(url);
    this.socket.binaryType = 'arraybuffer';
    this.decoder = new VideoDecoder({
      output: frame => {
        canvas.getContext('2d').drawImage(frame, 0, 0, canvas.width, canvas.height);
        frame.close();
        onFrame();
      },
      error: error => { console.error(error); this.socket.close(); }
    });
    this.config = {codec:layout.codec, codedWidth:layout.width, codedHeight:layout.height, optimizeForLatency:true, hardwareAcceleration:'prefer-hardware'};
    this.decoder.configure(this.config);
    this.needKey = true;
    this.socket.onmessage = event => {
      const data = new DataView(event.data);
      if (data.byteLength < 10) return;
      const key = data.getUint8(0) === 1;
      if (this.decoder.decodeQueueSize > 3) {
        this.decoder.reset();
        this.decoder.configure(this.config);
        this.needKey = true;
      }
      if (this.needKey && !key) return;
      this.needKey = false;
      this.decoder.decode(new EncodedVideoChunk({type:key?'key':'delta', timestamp:Number(data.getBigUint64(1)), data:new Uint8Array(event.data,9)}));
    };
    this.socket.onclose = onClose;
  }
  close() {
    this.socket.onclose = null;
    this.socket.close();
    if (this.decoder.state !== 'closed') this.decoder.close();
  }
}
