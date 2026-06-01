import os
import json
from http.server import SimpleHTTPRequestHandler, HTTPServer
import urllib.parse

PORT = 8000
IMG_DIR = "occlusion_raw_frames"

class AnnotatorHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed_path = urllib.parse.urlparse(self.path)
        
        # Custom endpoint to list images
        if parsed_path.path == '/list_images':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            if os.path.exists(IMG_DIR):
                files = sorted([f for f in os.listdir(IMG_DIR) if f.endswith('.jpg') or f.endswith('.png')])
            else:
                files = []
                
            self.wfile.write(json.dumps(files).encode('utf-8'))
            return
            
        # Default behavior: serve static files
        super().do_GET()

if __name__ == '__main__':
    server_address = ('', PORT)
    httpd = HTTPServer(server_address, AnnotatorHandler)
    print(f"Server running at http://localhost:{PORT}")
    print(f"Open http://localhost:{PORT}/annotator.html in your browser.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    httpd.server_close()
