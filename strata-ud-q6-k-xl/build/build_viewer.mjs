/* Bundle the viewer (Three.js + app) into one classic script so index.html
 * works straight off the filesystem with no module/CORS restrictions. */
import * as esbuild from 'esbuild';

const out = await esbuild.build({
  entryPoints: ['src/viewer.js'],
  bundle: true,
  format: 'iife',
  target: ['es2020'],
  minify: true,
  charset: 'utf8',
  legalComments: 'none',
  metafile: true,
  outfile: '../viewer.bundle.js',
  logLevel: 'info'
});
const bytes = Object.values(out.metafile.outputs)[0].bytes;
console.log('wrote viewer.bundle.js', (bytes / 1024).toFixed(0) + ' KB');
